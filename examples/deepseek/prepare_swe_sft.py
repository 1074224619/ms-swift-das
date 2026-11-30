#!/usr/bin/env python3
"""SWE-rebench-openhands-trajectories -> ms-swift SFT jsonl.

输入: nebius/SWE-rebench-openhands-trajectories 的 trajectories.parquet
输出: 每行 {"messages": [...OpenAI messages...], "tools": "<json string>"}

messages 保持 OpenAI 格式(assistant.tool_calls + role=tool),ms-swift 的
MessagesPreprocessor 会归一化为 tool_call/tool_response,deepseek_v41 的
agent_template 再按 DSML 格式渲染;tools 会拼进 system prompt。

用法:
  python3 -I prepare_swe_sft.py \
      --input SWE-rebench-openhands-trajectories/trajectories.parquet \
      --output /swe-rebench-openhands-sft/resolved.jsonl

常用选项:
  --include-unresolved   默认只保留 resolved==1 的成功轨迹
  --chunk-tokens N       把超长轨迹按 N tokens 切成多条样本(默认 0 不切)
  --limit N              只转换前 N 条(调试用)
  --dedup-instance       每个 instance_id 只保留一条轨迹
  --keep-mid-user        对话中间的 user 消息转成 tool 保留(默认丢掉这些轨迹)

对话中间的 user 消息是 OpenHands 运行时/harness 注入的观察(如
'Missing required argument ...'、'Please continue ...'),ms-swift 模板
要求 user 只能出现在开头,默认删掉这 0.3% 的轨迹;--keep-mid-user 会把
它们转成 tool(渲染成 <User> 轮次且不计 loss)。
"""
import argparse
import collections
import json
import os

import pyarrow.parquet as pq

ROLES = {'system', 'user', 'assistant', 'tool'}
# tools schema 在模板里约 3.6k tokens,切块时预留
TOOLS_TOKEN_RESERVE = 3600


def _norm_arguments(value):
    if isinstance(value, str):
        return value
    return json.dumps(value, ensure_ascii=False)


def to_swift_messages(traj):
    """OpenAI 轨迹 -> ms-swift 标准 messages. 返回 (messages, error)."""
    out = []
    for idx, m in enumerate(traj):
        role = m.get('role')
        if role not in ROLES:
            return None, f'unknown_role_{role}'
        content = m.get('content') or ''
        if role == 'assistant':
            msg = {'role': 'assistant', 'content': content}
            calls = m.get('tool_calls') or []
            if calls:
                norm = []
                for c in calls:
                    fn = c.get('function') or {}
                    name = fn.get('name')
                    if not name:
                        return None, 'empty_tool_name'
                    call = {
                        'type': c.get('type') or 'function',
                        'function': {
                            'name': name,
                            'arguments': _norm_arguments(fn.get('arguments', '')),
                        },
                    }
                    if c.get('id'):
                        call['id'] = c['id']
                    norm.append(call)
                msg['tool_calls'] = norm
            if not content and 'tool_calls' not in msg:
                continue  # 丢弃空 assistant 消息
            out.append(msg)
        elif role == 'tool':
            msg = {'role': 'tool', 'content': content}
            if m.get('name'):
                msg['name'] = m['name']
            if m.get('tool_call_id'):
                msg['tool_call_id'] = m['tool_call_id']
            out.append(msg)
        else:
            out.append({'role': role, 'content': content})

    if not out or out[0]['role'] != 'system':
        return None, 'no_leading_system'
    if len(out) < 3 or out[-1]['role'] != 'assistant':
        return None, 'bad_ending'
    # tool 消息必须挂在带 tool_calls 的 assistant 后面
    for i, msg in enumerate(out):
        if msg['role'] != 'tool':
            continue
        j = i - 1
        while j >= 0 and out[j]['role'] == 'tool':
            j -= 1
        if j < 0 or out[j]['role'] != 'assistant' or not out[j].get('tool_calls'):
            return None, 'orphan_tool_message'
        ids = {c.get('id') for c in out[j]['tool_calls'] if c.get('id')}
        tid = msg.get('tool_call_id')
        if ids and tid and tid not in ids:
            return None, 'tool_call_id_mismatch'
    return out, None


def normalize_mid_users(messages, stats):
    """把对话中间的 user 消息转成 tool / 合并到前一个 user。

    OpenHands 会在 assistant 或 tool 之后插入 user 角色的运行时观察,而
    ms-swift 模板只允许 user 出现在开头。agent template 对"没有 tool_calls
    的 assistant + tool"会渲染成 <User>... 轮次,所以转成 tool 语义一致,
    且 tool 内容不参与 loss。
    """
    out = []
    first_user_seen = False
    for msg in messages:
        role = msg['role']
        if role == 'user':
            if not first_user_seen:
                first_user_seen = True
                out.append(msg)
                continue
            if out and out[-1]['role'] == 'user':
                out[-1]['content'] = (out[-1].get('content') or '') + '\n\n' + (msg.get('content') or '')
                stats['mid_user_merged'] += 1
            else:
                out.append({'role': 'tool', 'content': msg.get('content') or ''})
                stats['mid_user_to_tool'] += 1
            continue
        out.append(msg)
    return out


def _estimate(text):
    # 保守估算: 英文/代码约 3 字符 1 token
    return max(1, len(text or '') // 3)


def _msg_cost(msg):
    cost = _estimate(msg.get('content'))
    for tc in (msg.get('tool_calls') or []):
        cost += _estimate(tc['function']['arguments']) + _estimate(tc['function']['name'])
    return cost


def _turns(messages):
    """messages[2:] 按 assistant 开头分组, tool 结果跟随所属 assistant。"""
    turns, cur = [], []
    for m in messages[2:]:
        if m['role'] == 'assistant':
            if cur:
                turns.append(cur)
            cur = [m]
        else:
            if not cur:
                cur = [m]
            else:
                cur.append(m)
    if cur:
        turns.append(cur)
    return turns


def chunk_messages(messages, budget):
    """保留 system+首个 user, 把后续轮次按 budget 切成多条样本。"""
    prefix = messages[:2]
    prefix_cost = sum(_msg_cost(m) for m in prefix) + TOOLS_TOKEN_RESERVE
    room = max(budget - prefix_cost, 1024)
    chunks, cur, cost = [], [], 0
    for turn in _turns(messages):
        turn_cost = sum(_msg_cost(m) for m in turn)
        if cur and cost + turn_cost > room:
            chunks.append(prefix + [m for t in cur for m in t])
            cur, cost = [], 0
        cur.append(turn)
        cost += turn_cost
    if cur:
        chunks.append(prefix + [m for t in cur for m in t])
    return chunks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--input', required=True)
    ap.add_argument('--output', required=True)
    ap.add_argument('--include-unresolved', action='store_true')
    ap.add_argument('--chunk-tokens', type=int, default=0)
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--dedup-instance', action='store_true')
    ap.add_argument('--keep-mid-user', action='store_true')
    args = ap.parse_args()

    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    pf = pq.ParquetFile(args.input)
    stats = collections.Counter()
    seen_instances = set()
    stop = False

    with open(args.output, 'w', encoding='utf-8') as fo:
        for batch in pf.iter_batches(batch_size=256, columns=['trajectory', 'tools', 'resolved', 'instance_id']):
            if stop:
                break
            for row in batch.to_pylist():
                if args.limit and stats['rows'] >= args.limit:
                    stop = True
                    break
                stats['rows'] += 1
                if not args.include_unresolved and row.get('resolved') != 1:
                    stats['skip_unresolved'] += 1
                    continue
                if args.dedup_instance:
                    inst = row.get('instance_id')
                    if inst in seen_instances:
                        stats['skip_dup_instance'] += 1
                        continue
                    seen_instances.add(inst)
                messages, err = to_swift_messages(row['trajectory'])
                if err:
                    stats['skip_' + err] += 1
                    continue
                if any(m['role'] == 'user' for m in messages[2:]):
                    if args.keep_mid_user:
                        messages = normalize_mid_users(messages, stats)
                    else:
                        stats['skip_mid_user'] += 1
                        continue
                tools = json.dumps(row.get('tools') or [], ensure_ascii=False)
                if args.chunk_tokens:
                    chunks = chunk_messages(messages, args.chunk_tokens)
                else:
                    chunks = [messages]
                for msgs in chunks:
                    fo.write(json.dumps({'messages': msgs, 'tools': tools}, ensure_ascii=False) + '\n')
                    stats['written'] += 1
                    stats['written_messages'] += len(msgs)

    print('[prepare_swe_sft] ' + json.dumps(dict(stats), ensure_ascii=False, sort_keys=True))


if __name__ == '__main__':
    main()

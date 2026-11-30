#!/bin/bash
# 批量采集 hostfile 里各节点的 HCU 显存占用（hy-smi --showmeminfo vram）、
# 节点内存（free -g）和节点平均算力利用率（hy-smi --showwaveutil）。
#
# 用法:
#   bash collect_hcu_mem.sh [hostfile] [node_num]
#     hostfile  一行一个主机名/IP（可带 slots=N、# 注释），默认
#               /mnt/wangxiangjie/ms-swift-das/examples/deepseek/hostfile
#     node_num  只采集前 N 个节点，默认 hostfile 全部
#
# 环境变量:
#   SSH_PORT          ssh 端口，默认 25950（与 run_train.sh 的 plm_rsh_args 一致）
#   SSH_USER          ssh 用户，默认 root
#   SSH_KEY           可选，ssh 私钥路径
#   HY_SMI            远端 hy-smi 路径，默认 /opt/hyhal/bin/hy-smi
#   HY_SMI_UTIL       算力利用率计数选项，默认 --showwaveutil
#   CONNECT_TIMEOUT   ssh 连接超时秒数，默认 8
#   CMD_TIMEOUT       单节点采集总超时秒数（防某节点挂住），默认 30
#                     （--showwaveutil 单次约 8 s，其他命令都是亚秒级）
#
# 输出:
#   - 每个节点一行: 各张 HCU 的已用显存(GiB)、本节点已用合计、单卡剩余最小值、
#     节点内存 used/total 与 available(GiB)、节点平均算力利用率(%)
#   - 集群汇总: 可达节点/卡数、总已用/总容量、最大单卡占用、最小单卡剩余、
#     内存合计、集群平均利用率
#   节点不可达或 hy-smi 报错时该行显示 FAILED，不影响其他节点。
#
# 例:
#   bash collect_hcu_mem.sh
#   bash collect_hcu_mem.sh ./hostfile 4
#   watch -n 30 bash collect_hcu_mem.sh
set -u

HOSTFILE=${1:-hostfile}
NODE_NUM=${2:-0}
SSH_PORT=${SSH_PORT:-25950}
SSH_USER=${SSH_USER:-root}
SSH_KEY=${SSH_KEY:-}
HY_SMI=${HY_SMI:-/opt/hyhal/bin/hy-smi}
HY_SMI_UTIL=${HY_SMI_UTIL:---showwaveutil}
CONNECT_TIMEOUT=${CONNECT_TIMEOUT:-8}
CMD_TIMEOUT=${CMD_TIMEOUT:-30}

if [ ! -f "${HOSTFILE}" ]; then
    echo "ERROR: hostfile not found: ${HOSTFILE}" >&2
    exit 1
fi

# 取主机列表: 去注释、取第一列、去重
mapfile -t HOSTS < <(sed -e 's/#.*//' "${HOSTFILE}" | awk 'NF {print $1}' | awk '!seen[$0]++')
if [ "${NODE_NUM}" -gt 0 ] 2>/dev/null; then
    HOSTS=("${HOSTS[@]:0:${NODE_NUM}}")
fi
if [ "${#HOSTS[@]}" -eq 0 ]; then
    echo "ERROR: no host found in ${HOSTFILE}" >&2
    exit 1
fi

TMPDIR=$(mktemp -d)
trap 'rm -rf "${TMPDIR}"' EXIT

SSH_ARGS=(-p "${SSH_PORT}" -o BatchMode=yes -o StrictHostKeyChecking=no
          -o ConnectTimeout="${CONNECT_TIMEOUT}")
[ -n "${SSH_KEY}" ] && SSH_ARGS+=(-i "${SSH_KEY}")

# 先打 hostname（短名后面用来展示），再取内存、显存和算力利用率
REMOTE_CMD="printf 'HOSTNAME=%s\n' \"\$(hostname)\"; free -g; ${HY_SMI} --showmeminfo vram 2>&1; ${HY_SMI} ${HY_SMI_UTIL} 2>&1"

collect_one() {
    local idx=$1 host=$2 out="${TMPDIR}/$1.out"
    : > "${out}"
    if [ "${host}" = "127.0.0.1" ] || [ "${host}" = "localhost" ]; then
        timeout "${CMD_TIMEOUT}" bash -c "${REMOTE_CMD}" >"${out}" 2>&1
    else
        timeout "${CMD_TIMEOUT}" ssh "${SSH_ARGS[@]}" "${SSH_USER}@${host}" "${REMOTE_CMD}" >"${out}" 2>&1
    fi
    echo $? > "${out}.rc"
}

# 所有节点并行采集
for i in "${!HOSTS[@]}"; do
    collect_one "$i" "${HOSTS[$i]}" &
done
wait

RAW="${TMPDIR}/raw.tsv"
: > "${RAW}"

for i in "${!HOSTS[@]}"; do
    host=${HOSTS[$i]}
    out="${TMPDIR}/${i}.out"
    rc=1
    [ -f "${out}.rc" ] && rc=$(cat "${out}.rc")

    name=$(sed -n 's/^HOSTNAME=//p' "${out}" | head -n 1)
    name=${name:-${host}}
    # train-xxx-master-0/master-xxx-worker-3 -> master-0 / worker-3
    short=$(printf '%s' "${name}" | sed -E 's/^.*-(master|worker)-([0-9]+)$/\1-\2/')

    if [ "${rc}" -ne 0 ] || ! grep -q "vram Total Used Memory (MiB)" "${out}" 2>/dev/null; then
        err=$(grep -vE '^(HOSTNAME=|$|=+$)' "${out}" | head -n 1 | cut -c1-80)
        if [ "${rc}" -eq 124 ]; then
            err="timeout after ${CMD_TIMEOUT}s"
        fi
        printf '%s\t%s\t%s\tFAILED\t%s\n' "$i" "${host}" "${short}" "${err:-ssh rc=${rc}}" >> "${RAW}"
        continue
    fi

    rows=$(awk -v idx="$i" -v host="${host}" -v name="${short}" '
        match($0, /HCU\[[0-9]+\]/) {
            dev = substr($0, RSTART + 4, RLENGTH - 5) + 0
            if ($0 ~ /vram Total Memory \(MiB\):/) {
                v = $NF; gsub(/[^0-9]/, "", v); total[dev] = v
            } else if ($0 ~ /vram Total Used Memory \(MiB\):/) {
                v = $NF; gsub(/[^0-9]/, "", v); used[dev] = v
            }
        }
        END {
            for (d in total)
                if (d in used)
                    printf "%s\t%s\t%s\t%d\t%s\t%s\n", idx, host, name, d, used[d], total[d]
        }
    ' "${out}" | sort -t$'\t' -k4,4n)
    if [ -z "${rows}" ]; then
        printf '%s\t%s\t%s\tFAILED\t%s\n' "$i" "${host}" "${short}" "hy-smi 输出里没有 HCU 显存信息" >> "${RAW}"
        continue
    fi
    printf '%s\n' "${rows}" >> "${RAW}"

    # 节点内存: free -g 的 Mem: 行 -> used / total / available (GiB)
    memline=$(awk '$1 == "Mem:" { printf "%s\t%s\t%s", $3, $2, $7; exit }' "${out}")
    if [ -n "${memline}" ]; then
        printf '%s\t%s\t%s\tMEM\t%s\n' "$i" "${host}" "${short}" "${memline}" >> "${RAW}"
    fi

    # 每卡算力利用率（wave util, %）
    urows=$(awk -v idx="$i" -v host="${host}" -v name="${short}" '
        match($0, /HCU\[[0-9]+\]/) && $0 ~ /wave util/ {
            dev = substr($0, RSTART + 4, RLENGTH - 5) + 0
            v = $NF; gsub(/[^0-9.]/, "", v)
            printf "%s\t%s\t%s\tWAVE\t%d\t%s\n", idx, host, name, dev, v
        }
    ' "${out}")
    if [ -n "${urows}" ]; then
        printf '%s\n' "${urows}" >> "${RAW}"
    fi
done

# 渲染表格 + 汇总
awk -F'\t' '
    BEGIN { maxidx = -1; maxdev = -1 }
    $4 == "FAILED" {
        failed[$1] = 1; ip[$1] = $2; nm[$1] = $3; perr[$1] = $5
        if ($1 + 0 > maxidx) maxidx = $1 + 0
        next
    }
    $4 == "MEM" {
        ip[$1] = $2; nm[$1] = $3
        mem_used[$1] = $5 + 0; mem_total[$1] = $6 + 0; mem_avail[$1] = $7 + 0
        if ($1 + 0 > maxidx) maxidx = $1 + 0
        next
    }
    $4 == "WAVE" {
        ip[$1] = $2; nm[$1] = $3
        wave[$1, $5] = $6 + 0
        if ($5 + 0 > maxdev) maxdev = $5 + 0
        if ($1 + 0 > maxidx) maxidx = $1 + 0
        next
    }
    {
        ip[$1] = $2; nm[$1] = $3
        used[$1, $4] = $5; total[$1, $4] = $6
        if ($4 + 0 > maxdev) maxdev = $4 + 0
        if ($1 + 0 > maxidx) maxidx = $1 + 0
        nodes[$1] = 1
    }
    END {
        printf "\n=== HCU 显存 / 节点内存 / 算力利用率 ===\n"
        printf "%-3s %-12s %-16s", "#", "node", "ip"
        for (d = 0; d <= maxdev; d++) printf "%6s", "HCU" d
        printf "%11s %10s %16s %10s %10s\n", "used_GiB", "free_min", "mem_used/total", "mem_avail", "HCU%(avg)"

        for (i = 0; i <= maxidx; i++) {
            if (!(i in ip)) continue
            if (i in failed) {
                printf "%-3d %-12s %-16s  FAILED: %s\n", i, nm[i], ip[i], perr[i]
                continue
            }
            printf "%-3d %-12s %-16s", i, nm[i], ip[i]
            nused = 0; nfree = -1
            for (d = 0; d <= maxdev; d++) {
                if ((i, d) in used) {
                    u = used[i, d] / 1024
                    printf "%6.1f", u
                    nused += used[i, d]
                    f = (total[i, d] - used[i, d]) / 1024
                    if (nfree < 0 || f < nfree) nfree = f
                } else {
                    printf "%6s", "-"
                }
            }
            printf "%11.1f %10.1f", nused / 1024, (nfree < 0 ? 0 : nfree)

            # 节点内存 used/total + available
            if (i in mem_total) {
                printf " %8.0f/%-7.0f%10.0f", mem_used[i], mem_total[i], mem_avail[i]
            } else {
                printf " %8s %-7s%10s", "-", "-", "-"
            }

            # 节点平均算力利用率（有数据的卡求平均）
            ucnt = 0; usum = 0
            for (key in wave) {
                split(key, a, SUBSEP)
                if (a[1] + 0 == i + 0) { ucnt++; usum += wave[key] }
            }
            uavg[i] = (ucnt > 0 ? usum / ucnt : -1)
            if (ucnt > 0) printf "%9.1f%%\n", uavg[i]
            else printf "%10s\n", "-"
        }

        # 汇总
        nnode = 0; ncard = 0; sum_used = 0; sum_total = 0
        maxu = -1; maxu_where = ""; minf = -1; minf_where = ""
        for (key in used) {
            split(key, a, SUBSEP); i = a[1]; d = a[2]
            u = used[key]; t = total[key]
            ncard++; sum_used += u; sum_total += t
            if (u > maxu) { maxu = u; maxu_where = nm[i] " " ip[i] " HCU" d }
            f = t - u
            if (minf < 0 || f < minf) { minf = f; minf_where = nm[i] " " ip[i] " HCU" d }
        }
        for (i in nodes) nnode++
        nfail = 0
        for (i in failed) nfail++

        printf "\n=== 汇总 ===\n"
        printf "节点: %d/%d 可达", nnode, nnode + nfail
        if (nfail > 0) printf " (FAILED: %d)", nfail
        printf ", 卡数: %d\n", ncard
        if (ncard > 0) {
            printf "显存已用: %.1f / %.1f GiB (%.1f%%)\n", sum_used / 1024, sum_total / 1024,
                   100.0 * sum_used / sum_total
            printf "最大单卡占用: %.1f GiB (%s)\n", maxu / 1024, maxu_where
            printf "最小单卡剩余: %.1f GiB (%s)\n", minf / 1024, minf_where
        }

        nmem = 0; mem_u = 0; mem_t = 0; mem_a = 0
        for (i in mem_total) { nmem++; mem_u += mem_used[i]; mem_t += mem_total[i]; mem_a += mem_avail[i] }
        if (nmem > 0) {
            printf "节点内存: 已用 %.0f / %.0f GiB (%.1f%%), 可用合计 %.0f GiB\n",
                   mem_u, mem_t, 100.0 * mem_u / mem_t, mem_a
        }

        util_sum = 0; util_n = 0
        bestavg = -1; bestavg_where = ""
        for (i in uavg) {
            ucnt = 0; usum = 0
            for (key in wave) {
                split(key, a, SUBSEP)
                if (a[1] + 0 == i + 0) { ucnt++; usum += wave[key] }
            }
            if (ucnt == 0) continue
            util_n += ucnt; util_sum += usum
            if (usum / ucnt > bestavg) { bestavg = usum / ucnt; bestavg_where = nm[i] " " ip[i] }
        }
        if (util_n > 0) {
            printf "算力利用率: 集群平均 %.1f%%（%d 张卡），单节点最高 %.1f%% (%s)\n",
                   util_sum / util_n, util_n, bestavg, bestavg_where
        }
    }
' "${RAW}"

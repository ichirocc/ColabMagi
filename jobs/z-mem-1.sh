# magi-phone-job: z-mem-1
# Rust の書き直しの担当から（12-28）：スマホ全体のメモリーの実数。10 分ごとに 7 回（約 1 時間、使っているときと使っていないときの両方を拾う）
set -u
for i in 1 2 3 4 5 6 7; do
  echo "== $(date '+%F %T')"
  grep -E '^(MemTotal|MemFree|MemAvailable|Cached|SwapTotal|SwapFree|AnonPages|Mapped)' /proc/meminfo
  [ "$i" = 7 ] || sleep 600
done

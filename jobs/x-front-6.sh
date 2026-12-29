# magi-phone-job: x-front-6
# magi-phone-unplugged: only
# magi-phone-front: only
# 聞き取りに速いコアを分ける方式（PR 467 の 66c29e49、own 4 / own 3）を、6 スレッドで hearing first と比べる。w-build-4 が組み立てたもの。約 6 分。
set -euxo pipefail
state() {
  date '+%F %T'
  grep -E '^(MemTotal|MemFree|MemAvailable|Cached|SwapTotal|SwapFree|AnonPages|Mapped)' /proc/meminfo || true
  termux-battery-status 2>/dev/null | grep -E 'plugged|percentage|temperature' || true
  grep Cpus_allowed_list /proc/self/status || true
  grep -E 'cpuset|cpu:' /proc/self/cgroup || true
  for c in /sys/devices/system/cpu/cpu[0-9]*; do echo "$(basename "$c") max $(cat "$c/cpufreq/cpuinfo_max_freq" 2>/dev/null) cur $(cat "$c/cpufreq/scaling_cur_freq" 2>/dev/null)"; done
}
state
state
B=$HOME/.magi-phone/cache/bin-66c29e49; E=$B
gzip -dc "$B/plamo.gz" > plamo.gguf
mkdir -p m; unzip -qo "$HOME/.magi-phone/cache/Parakeet_ja_v5.zip" -d m
md=$(dirname "$(find m -name encoder.int8.onnx | head -1)")
rc=0
# own 4 は cpu7 が要る：前面から外れると分けずに動くので、前後と間でコアの許可を記録する
echo "== both th=6"
MODES="hearing first,own 4,own 3" $E/both_bench "$md" plamo.gguf 6 12 || rc=1
grep Cpus_allowed_list /proc/self/status; termux-battery-status | grep temperature || true
echo "== both th=6 every 6000"
EVERY=6000 MODES="hearing first,own 4,own 3" $E/both_bench "$md" plamo.gguf 6 12 || rc=1
# 毎回の表の写し（12 MB）をやめた分を、聞き取りだけで比べる（印は同じはず）
for r in 1 2; do
  echo "== keep constants th=6 round $r"
  RTRANSLATOR_KEEP_CONSTANTS=1 RTRANSLATOR_THREADS=6 ENC_HASH=1 $E/parakeet_bench "$md" 10 10 10 10 10 || rc=1
  echo "== no keep th=6 round $r"
  RTRANSLATOR_THREADS=6 ENC_HASH=1 $E/parakeet_bench "$md" 10 10 10 10 10 || rc=1
done
grep Cpus_allowed_list /proc/self/status
state
exit $rc

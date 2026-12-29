# magi-phone-job: z-off-3
# magi-phone-unplugged: only
# 前面にないとき（使えるコアが 0〜6）、6 スレッドを 5 コアに収めるのをやめると速くなるかを比べる（MagiTranslator PR 550 の d12f411f、both_bench、EVERY=6000）。
# 見るのは hearing の ms、a sentence の ms、different results が 0 であること。前面でなくてよい（前面なら比べにならないので、コアの許可を記録する）。
set -euxo pipefail
for t in git cargo curl unzip gzip tee sha256sum taskset; do command -v $t; done   # 足りない道具は、組み立てる前に分かるように
state() {
  date '+%F %T'
  grep -E '^(MemTotal|MemFree|MemAvailable|Cached|SwapTotal|SwapFree|AnonPages|Mapped)' /proc/meminfo || true
  termux-battery-status 2>/dev/null | grep -E 'plugged|percentage|temperature' || true
  grep Cpus_allowed_list /proc/self/status || true
  grep -E 'cpuset|cpu:' /proc/self/cgroup || true
  for c in /sys/devices/system/cpu/cpu[0-9]*; do echo "$(basename "$c") max $(cat "$c/cpufreq/cpuinfo_max_freq" 2>/dev/null) cur $(cat "$c/cpufreq/scaling_cur_freq" 2>/dev/null)"; done
}
state
C=$HOME/.magi-phone/cache; mkdir -p "$C" m
# 大きな取り込みはしない：聞き取りのモデルは rust-bench-u1 が残したものだけを使う
Z=$C/Parakeet_ja_v5.zip
echo "f3c6bfba176a0f7332cc6aded34311de2366be210a350c316b539e9ea283f434  $Z" | sha256sum -c -
# 要るフォルダだけを取る
for i in 1 2 3; do
  rm -rf src; git init -q src; git -C src remote add origin https://github.com/ichirocc/MagiTranslator
  git -C src sparse-checkout set rtranslator-native magi-text app/src/main/resources/jane \
    && git -C src fetch -q --depth 1 --filter=blob:none origin d12f411ff397f657ae6d59b4d6b3aa07a5172169 \
    && git -C src checkout -q FETCH_HEAD && break
  sleep $((i*30))
done
git -C src log -1 --format='%H %ci'
( cd src/rtranslator-native && cargo build --release --example both_bench )
E=$PWD/src/rtranslator-native/target/release/examples
gzip -dc "$C/bin-8492ef98/plamo.gz" > plamo.gguf
unzip -qo "$Z" -d m; md=$(dirname "$(find m -name encoder.int8.onnx | head -1)")
( set +x; while [ ! -e stop ]; do echo "$(date +%s%3N) $(termux-battery-status | tr -d ' \n')"; sleep 2; done ) > "$OUT/power.txt" 2>&1 &
w=$!
rc=0
# 1 行ごとに時刻(ms)を付ける：どの行の間の電流かを後で分ける
stamp() { set +x; while IFS= read -r l; do echo "$(date +%s%3N) $l"; done; }
for r in 1 2; do
  grep Cpus_allowed_list /proc/self/status
  echo "== no core cap round $r $(date +%s%3N)"
  MODES="hearing first,screen off" EVERY=6000 RTRANSLATOR_NO_CORE_CAP=1 "$E/both_bench" "$md" plamo.gguf 6 12 2>&1 | stamp || rc=1
  echo "== core cap (as now) round $r $(date +%s%3N)"
  MODES="hearing first,screen off" EVERY=6000 "$E/both_bench" "$md" plamo.gguf 6 12 2>&1 | stamp || rc=1
done
touch stop; wait $w || true
state
exit $rc

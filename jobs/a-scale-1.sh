# magi-phone-job: a-scale-1
# magi-phone-unplugged: only
# スレッドを増やしても行列の計算が伸びない理由を分ける（クロックの立ち上がり、ページフォールト、メモリーの帯域）。モデルは使わない。
set -eux
state() {
  date '+%F %T'
  termux-battery-status 2>/dev/null | grep -E 'plugged|percentage|temperature' || true
  grep Cpus_allowed_list /proc/self/status || true
  cat /proc/self/cgroup || true
  for c in /sys/devices/system/cpu/cpu[0-9]*; do echo "$(basename "$c") max $(cat "$c/cpufreq/cpuinfo_max_freq" 2>/dev/null) cur $(cat "$c/cpufreq/scaling_cur_freq" 2>/dev/null)"; done
}
for i in 1 2 3; do
  rm -rf src; git init -q src; git -C src remote add origin https://github.com/ichirocc/MagiTranslator
  git -C src sparse-checkout set rtranslator-native magi-text app/src/main/resources/jane \
    && git -C src fetch -q --depth 1 --filter=blob:none origin dc2a6ef2d20f1d329fbb90d3f6f392f4cf12d08f \
    && git -C src checkout -q FETCH_HEAD && break
  sleep $((i*30))
done
git -C src log -1 --format='%H %ci'
( cd src/rtranslator-native && cargo build --release --example scale_bench )
sleep 20
rc=0
for n in 1 2; do
  state; echo "== scale $n"; src/rtranslator-native/target/release/examples/scale_bench | tee scale.txt
  tail -n 1 scale.txt | grep -qxE 'true|false' || rc=1
  sleep 20
done
state
exit $rc

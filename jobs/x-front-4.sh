# magi-phone-job: x-front-4
# magi-phone-unplugged: only
# magi-phone-front: only
# 画面が点いて前面にあるときの速さ（PR 370 の e52d97e8、w-build-2 が組み立てたもの）。クロックを上げる頼み方（BOOST=clamp は uclamp、hint は ADPF、spike は一度きりの重い仕事の知らせ）と、
# 翻訳を止める時間の上限を見る。翻訳は中身の無いモデルなので、方式どうしの 1 文の時間の比だけを見る。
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
B=$HOME/.magi-phone/cache/bin-e52d97e8; E=$B
gzip -dc "$B/plamo.gz" > plamo.gguf
mkdir -p m; unzip -qo "$HOME/.magi-phone/cache/Parakeet_ja_v5.zip" -d m
md=$(dirname "$(find m -name encoder.int8.onnx | head -1)")
rc=0
# RT_PROFILE=1：演算ごとの時間を出す（結果は変わらない）
hear() { RT_PROFILE=1 ENC_HASH=1 $E/parakeet_bench "$md" 10 10 10 10 | tee hear.txt || rc=1
  [ "$(grep -c 'hash 8dbb0ac349625a95' hear.txt)" = 4 ] || rc=1; sleep 5; }
for n in 1 2; do
  state
  for th in 1 4; do
    export RTRANSLATOR_THREADS=$th
    for b in none clamp hint spike; do
      echo "== hear $n th=$th boost=$b"
      if [ $b = none ]; then unset BOOST; else export BOOST=$b; fi
      hear
    done
  done
done
unset BOOST RTRANSLATOR_THREADS
state
# 5 本と 6 本：聞き取りの既定を、翻訳と同時のときの値で決めるため。録音はしないので、音の取りこぼしは分からない
for th in 4 5 6; do
  echo "== both th=$th"; RTRANSLATOR_THREADS=$th $E/both_bench "$md" plamo.gguf $th 3 || rc=1
  termux-battery-status | grep temperature || true
done
state
exit $rc

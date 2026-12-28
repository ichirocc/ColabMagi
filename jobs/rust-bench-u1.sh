# magi-phone-job: rust-bench-u1
# magi-phone-unplugged: ok
# 充電していないとき（ふだん使っているとき）の速さ。始めと終わりの電池も記録する
# Rust の書き直しの担当から（12-28）：Pixel の大小のコアで、量子化の行列積と Parakeet のエンコーダーを測る。録音は使わない。
set -eux
# スマホ全体のメモリーの空き（始めと終わりの 2 回）
date '+%F %T'; grep -E '^(MemTotal|MemFree|MemAvailable|Cached|SwapTotal|SwapFree|AnonPages|Mapped)' /proc/meminfo || true
termux-battery-status | grep -E "plugged|percentage|temperature" || true
# リポジトリは 2.1 GB（大半が models/ と app/）。要る 2 つのフォルダ（約 6 MB）だけを取る。切れたらやり直す
for i in 1 2 3; do
  rm -rf src
  git clone -q --depth 1 --filter=blob:none --sparse -b v3.0.0-magi.574 https://github.com/ichirocc/MagiTranslator src \
    && git -C src sparse-checkout set rtranslator-native magi-text app/src/main/resources/jane && break
  sleep $((i*30))
done
test -f src/rtranslator-native/Cargo.toml
# どのコアで動けているか（背景の仕事は小さいコアだけに閉じ込められることがある）
grep -E 'Cpus_allowed_list|voluntary' /proc/self/status || true
cat /proc/self/cgroup || true
nproc; for c in /sys/devices/system/cpu/cpu[0-9]*; do echo "$(basename $c) max $(cat $c/cpufreq/cpuinfo_max_freq 2>/dev/null) cur $(cat $c/cpufreq/scaling_cur_freq 2>/dev/null)"; done
cat /sys/fs/cgroup/cpuset.cpus.effective 2>/dev/null || true
termux-battery-status 2>/dev/null | grep -E 'temperature|plugged' || true
git -C src log -1 --format='%H %ci'
cd src/rtranslator-native
cargo build --release --example qgemm_bench --example parakeet_bench
cargo test --release --lib 2>&1 | tail -5
# モデル（474 MB）はスマホに残して使い回す。途中で切れたら続きから取る
C=$HOME/.magi-phone/cache; mkdir -p "$C" m
Z=$C/Parakeet_ja_v5.zip
if [ ! -s "$Z" ]; then
  for i in 1 2 3 4 5; do
    curl -fsSL -C - -o "$Z.part" https://github.com/ichirocc/ColabMagi/releases/download/parakeet-ja-v5/Parakeet_ja_v5.zip && break
    sleep $((i*15))
  done
  unzip -tq "$Z.part" || { rm -f "$Z.part"; exit 1; }
  mv "$Z.part" "$Z"
fi
unzip -qo "$Z" -d m
md=$(dirname "$(find m -name encoder.int8.onnx | head -1)")
E=target/release/examples
for th in 1 2 4 6 7 8; do echo "== qgemm th=$th"; RTRANSLATOR_THREADS=$th $E/qgemm_bench 126; sleep 30; done
for th in 1 2 4 6 7 8; do grep Cpus_allowed_list /proc/self/status; echo "== parakeet th=$th"; RT_PROFILE=1 RTRANSLATOR_THREADS=$th ENC_HASH=1 $E/parakeet_bench "$md" 10 10; sleep 30; done
termux-battery-status | grep -E "plugged|percentage|temperature" || true
date '+%F %T'; grep -E '^(MemTotal|MemFree|MemAvailable|Cached|SwapTotal|SwapFree|AnonPages|Mapped)' /proc/meminfo || true

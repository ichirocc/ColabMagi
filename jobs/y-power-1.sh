# magi-phone-job: y-power-1
# magi-phone-unplugged: only
# 同じ量の聞き取り（10 秒の音を 30 回）を、スレッド 1 本と 4 本でしたときの電池の減りと、置き場の使い回しありなしのメモリー。
# 電流は電池の測定値なので、画面やほかのアプリの分も入る。何もしない時間を挟み、順番を入れ替えて比べる。w-build-1 が組み立てたものを使う。
set -euxo pipefail
B=$HOME/.magi-phone/cache/bin-8492ef98
mkdir -p m; unzip -qo "$HOME/.magi-phone/cache/Parakeet_ja_v5.zip" -d m
md=$(dirname "$(find m -name encoder.int8.onnx | head -1)")
termux-battery-status
# 時刻(ms) 今の作業 電池の状態(1 行) 使えるコア cpuset
echo idle > phase
( set +x; while [ ! -e stop ]; do
    echo "$(date +%s%3N) $(cat phase) $(termux-battery-status | tr -d ' \n') $(sed -n 's/^Cpus_allowed_list:[[:space:]]*//p' /proc/self/status) $(grep -o 'cpuset:.*' /proc/self/cgroup)"
    sleep 2; done ) > "$OUT/power.txt" 2>&1 &
w=$!
rc=0
n30=$(printf '10 %.0s' $(seq 1 30))
work() {  # 名前 スレッド数 [NO_KEEP]
  echo "$1" > phase
  if [ -n "${3:-}" ]; then export NO_KEEP=1; else unset NO_KEEP; fi
  RTRANSLATOR_THREADS=$2 ENC_HASH=1 "$B/parakeet_bench" "$md" $n30 > hear.txt & local p=$! peak=0 a t0; t0=$(date +%s%3N)
  { set +x; } 2>/dev/null
  while kill -0 $p 2>/dev/null; do
    a=$(sed -n 's/^RssAnon:[^0-9]*\([0-9]*\).*/\1/p' /proc/$p/status 2>/dev/null) || a=0
    [ "${a:-0}" -le "$peak" ] || peak=$a
    sleep 0.2
  done
  set -x
  wait $p || rc=1
  echo "== $1 th=$2 keep=${3:-yes} $(( $(date +%s%3N) - t0 )) ms, RssAnon peak $((peak/1024)) MB"
  sed -n 's/.*encoder \([0-9]*\) ms.*/\1/p' hear.txt | tr '\n' ' '; echo
  [ "$(grep -c 'hash 8dbb0ac349625a95' hear.txt)" = 30 ] || rc=1
  echo idle > phase; sleep 25
}
sleep 25
for r in 1 2; do
  work one 1; work four 4; work four 4; work one 1
done
work one_nokeep 1 no; work four_nokeep 4 no
touch stop; wait $w || true
termux-battery-status
exit $rc

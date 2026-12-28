#!/data/data/com.termux/files/usr/bin/bash
# magi-phone-runner: 11
# スマホ（Termux）で、署名つきの仕事を 1 つ取りに行って回す。Android の予約（termux-job-scheduler）が 15 分ごとに起こす。
# 仕事 = ColabMagi の仕事の枝 の jobs/<id>.sh と、その ed25519 署名 jobs/<id>.sh.sig。署名が合わないものは動かさない。
# 結果 = 出力とログを age で暗号にして、非公開リポジトリ magi-phone-results の main の results/<id>.age へ。秘密鍵はスマホに置かない。
set -u
H=$HOME/.magi-phone
REPO=${MAGI_PHONE_REPO:-https://github.com/ichirocc/ColabMagi}
PUSH=${MAGI_PHONE_PUSH:-https://github.com/ichirocc/magi-phone-results}   # 中身も鍵も無い非公開の置き場
# トークンは URL に入れない（git のエラー文や画面に出ないように）。ヘッダーで渡す
auth() { [ -s "$H/token" ] && echo "http.extraHeader=Authorization: Basic $(printf 'x-access-token:%s' "$(cat "$H/token")" | base64 | tr -d '\n')" || echo "core.askPass=true"; }
MAX_C=${MAGI_PHONE_MAX_C:-40}      # 電池の温度（℃）がこれ以上なら止める
START_C=${MAGI_PHONE_START_C:-38}  # 始めるのはこれ未満のときだけ（止めてすぐ再開を繰り返さない）
UNPLUG_START=${MAGI_PHONE_UNPLUG_START:-60}  # 充電していないときも動いてよい仕事（先頭近くに「# magi-phone-unplugged: ok」）は、電池がこれ以上で始め
UNPLUG_STOP=${MAGI_PHONE_UNPLUG_STOP:-40}    # これ未満で止める
MIN_PCT=${MAGI_PHONE_MIN_PCT:-50}  # 電池の残り（%）がこれ未満なら始めない
mkdir -p "$H/done" "$H/work"
if [ "${1:-}" = stop ]; then        # ラッパーアプリから：動いている仕事を止める（やり直しは次の回）
  echo "${2:-止める指示}" > "$H/stopreason"
  if [ -s "$H/running" ]; then read -r p _ < "$H/running"; kill -TERM -- -"$p" 2>/dev/null; sleep 5; kill -KILL -- -"$p" 2>/dev/null; fi
  echo "止めた"; exit 0
fi
if [ "${1:-}" = status ]; then tail -n "${2:-5}" "$H/tick.log" 2>/dev/null; exit 0; fi
if [ "${1:-}" = state ]; then                 # ラッパーアプリの表示用：「回している ID 分」か「待っている」と、仕組みの版
  touch "$H/heartbeat"                        # ラッパーアプリが見張っている印（回している間は 1 分ごとに来る）
  if [ -s "$H/running" ] && read -r p i t < "$H/running" && kill -0 "$p" 2>/dev/null; then
    echo "running $i $(( ($(date +%s) - t) / 60 ))"; else echo idle; fi
  sed -n 's/^# magi-phone-runner: //p' "$0" | head -n 1; exit 0
fi
[ -z "${1:-}" ] || { echo "知らない指示: $1"; exit 2; }   # 仕事を回すのは引数なしのときだけ
command -v flock >/dev/null && command -v setsid >/dev/null || pkg install -y util-linux < /dev/null > /dev/null 2>&1
exec 9>"$H/lock"
flock -n 9 || { echo "前の回がまだ動いている"; exit 0; }
log() { echo "$(date '+%F %T') $*" | tee -a "$H/tick.log"; }

battery() { termux-battery-status 2>/dev/null | jq -r "$1"; }
ok_to_run() {
  if [ "${MAGI_PHONE_EXT:-}" = 1 ]; then      # ラッパーアプリ（phone/app）が電池と温度を見ている。見張りが 5 分来なければ止める
    [ -z "${pid:-}" ] || [ -n "$(find "$H/heartbeat" -mmin -5 2>/dev/null)" ] || { echo "ラッパーアプリの見張りが止まった"; return 1; }
    return 0
  fi
  local plug pct temp
  command -v termux-battery-status >/dev/null || { echo "termux-battery-status が無い"; return 1; }
  plug=$(battery .plugged); pct=$(battery .percentage); temp=$(battery .temperature)
  [ -n "$plug" ] || { echo "電池の状態を読めない"; return 1; }
  if [ "$plug" = UNPLUGGED ]; then
    [ "${UNPLUG_OK:-0}" = 1 ] || { echo "充電していない"; return 1; }
    [ "${pct%.*}" -ge "$([ -n "${pid:-}" ] && echo "$UNPLUG_STOP" || echo "$UNPLUG_START")" ] || { echo "充電なしで電池 $pct%"; return 1; }
  else
    [ "${pct%.*}" -ge "$MIN_PCT" ] || { echo "電池 $pct%"; return 1; }
  fi
  [ "${temp%.*}" -lt "$([ -n "${pid:-}" ] && echo "$MAX_C" || echo "$START_C")" ] || { echo "温度 $temp"; return 1; }
}

# 途中経過：回している仕事・電池・最近の記録を、結果と同じ鍵で暗号にして status の枝へ置く（毎回 1 つだけ残す）。失敗しても仕事は止めない
report() {
  [ -s "$H/token" ] || return 0
  local d; d=$(mktemp -d) || return 0
  {
    date '+%F %T'
    if [ -s "$H/running" ]; then read -r _ i t < "$H/running"; echo "running $i $(( ($(date +%s) - t) / 60 ))"
      grep -E '^== ' "$H/work/$i/out/job.log" | tail -n 1; tail -n 3 "$H/work/$i/out/job.log"
    else echo idle; fi
    termux-battery-status 2>/dev/null | jq -c '{plugged,percentage,temperature}'
    echo "runner $(sed -n 's/^# magi-phone-runner: //p' "$H/tick.sh" | head -n 1)"; ls "$H/done" | tr '\n' ' '; echo
    tail -n 6 "$H/tick.log"
  } 2>/dev/null | age -r "$(cat "$H/results_age_pub.txt")" > "$d/status.age"
  ( cd "$d" && git init -q && git add status.age && git -c user.name=magi-phone -c user.email=magi-phone@users.noreply.github.com commit -qm status \
    && GIT_TERMINAL_PROMPT=0 timeout 60 git -c "$(auth)" push -qf "$PUSH" HEAD:refs/heads/status ) >/dev/null 2>&1
  rm -rf "$d"; return 0
}
trap report EXIT

why=$(UNPLUG_OK=1 ok_to_run) || { log "待つ: $why"; exit 0; }   # 仕事ごとの判定は下で

# 仕事の一覧（公開の枝。読むだけなので鍵は要らない）
J=$H/jobs
if [ -d "$J/.git" ]; then git -C "$J" fetch -q --depth 1 origin claude/project-thread-gsdg8a-phone-jobs && git -C "$J" reset -q --hard FETCH_HEAD
else git clone -q --depth 1 -b claude/project-thread-gsdg8a-phone-jobs "$REPO" "$J"; fi || { log "仕事の一覧を取れない"; exit 0; }

# 仕組みそのものの更新：仕事の枝の runner/tick.sh（署名つき・版の番号が今より大きいもの）に入れ替えて、やり直す
N=$J/runner/tick.sh
ver() { v=$(sed -n 's/^# magi-phone-runner: \([0-9]*\)$/\1/p' "$1" | head -n 1); echo "${v:-0}"; }
if [ -f "$N" ] && [ "$(ver "$N")" -gt "$(ver "$H/tick.sh")" ] 2>/dev/null \
   && openssl pkeyutl -verify -rawin -pubin -inkey "$H/jobs_sign_pub.pem" -in "$N" -sigfile "$N.sig" >/dev/null 2>&1; then
  cp "$N" "$H/tick.sh.new" && chmod 700 "$H/tick.sh.new" && mv "$H/tick.sh.new" "$H/tick.sh"
  log "仕組みを版 $(ver "$H/tick.sh") に入れ替えた"
  exec 9>&-; exec bash "$H/tick.sh" "$@"
fi

# 版 6 から、予約は充電していなくても起こす（充電なしで動いてよいかは仕事ごと）。古い予約を一度だけ入れ直す
if [ -z "${MAGI_PHONE_EXT:-}" ] && [ ! -e "$H/sched.6" ] && [ -x "$H/schedule.sh" -o -f "$H/schedule.sh" ] && command -v termux-job-scheduler >/dev/null; then
  termux-job-scheduler --job-id 4711 --script "$H/tick.sh" --period-ms 900000 --battery-not-low true --persisted true >/dev/null 2>&1 \
    && touch "$H/sched.6" && log "予約を入れ直した（充電していなくても 15 分ごと）"
fi

for s in $(ls "$J"/jobs/*.sh 2>/dev/null | sort); do
  id=$(basename "$s" .sh)
  [ -e "$H/done/$id" ] && continue
  if ! openssl pkeyutl -verify -rawin -pubin -inkey "$H/jobs_sign_pub.pem" -in "$s" -sigfile "$s.sig" >/dev/null 2>&1; then
    log "$id: 署名が合わない。動かさない"; touch "$H/done/$id"; continue
  fi
  if [ "$(head -n 1 "$s")" != "# magi-phone-job: $id" ]; then
    log "$id: 署名の中の ID が違う。動かさない"; touch "$H/done/$id"; continue
  fi
  UNPLUG_OK=0; head -n 5 "$s" | grep -qxE '# magi-phone-unplugged: (ok|only)' && UNPLUG_OK=1
  why=$(ok_to_run) || { log "$id: 待つ: $why"; continue; }
  # only = ふだん使うときの速さを測る仕事。充電中は始めない（始めたあとに充電しても止めない）
  if head -n 5 "$s" | grep -qx '# magi-phone-unplugged: only' && [ "$(battery .plugged)" != UNPLUGGED ]; then log "$id: 待つ: 充電中"; continue; fi
  # front = 画面が点いて Termux が前面にあるときの速さを測る仕事。前面でなければ始めない
  if head -n 5 "$s" | grep -qx '# magi-phone-front: only' && ! grep -q 'cpuset:/top-app' "${MAGI_PHONE_CGROUP:-/proc/self/cgroup}"; then log "$id: 待つ: Termux が前面でない"; continue; fi
  W=$H/work/$id; rm -rf "$W"; mkdir -p "$W/out"; cp "$s" "$W/job.sh"
  log "$id: 始める"
  # ふだんの速さを測る仕事（only）は、アプリと同じ優先度で動かす。ほかの仕事は譲る
  NICE=10; head -n 5 "$s" | grep -qx '# magi-phone-unplugged: only' && NICE=0
  termux-wake-lock 2>/dev/null
  start=$(date +%s)
  ( cd "$W" && OUT="$W/out" exec setsid nice -n $NICE bash job.sh ) > "$W/out/job.log" 2>&1 &
  pid=$!; stop=""; echo "$pid $id $start" > "$H/running"; rm -f "$H/stopreason"; touch "$H/heartbeat"
  k=0
  while kill -0 $pid 2>/dev/null; do
    [ $((k % 30)) != 3 ] || ( trap - EXIT; report ) 9>&- &    # 始めて 1 分後と、その後 10 分ごと
    k=$((k+1)); sleep 20
    why=$(ok_to_run) || { stop="$why"; kill -TERM -- -$pid 2>/dev/null; sleep 5; kill -KILL -- -$pid 2>/dev/null; break; }
  done
  wait $pid; rc=$?
  rm -f "$H/running"
  [ -s "$H/stopreason" ] && { stop=$(cat "$H/stopreason"); rm -f "$H/stopreason"; }
  termux-wake-unlock 2>/dev/null
  end=$(date +%s)
  if [ -n "$stop" ]; then
    n=$(( $(cat "$H/stops.$id" 2>/dev/null || echo 0) + 1 )); echo $n > "$H/stops.$id"
    if [ $n -lt 3 ]; then log "$id: 止めた（$stop）。次に条件がそろったらやり直す（$n 回目）"; exit 0; fi
    log "$id: 3 回止まったので、ここまでの出力を返す（$stop）"; rc=-1
  fi
  printf '{"id":"%s","rc":%d,"start":%d,"end":%d,"model":"%s","cores":%d,"plugged":"%s","pct":"%s"}\n' "$id" "$rc" "$start" "$end" \
    "$(getprop ro.product.model)" "$(nproc)" "$(battery .plugged)" "$(battery .percentage)" > "$W/out/run.json"
  tar -C "$W" -czf - out | age -r "$(cat "$H/results_age_pub.txt")" > "$W/$id.age"
  R=$H/results
  rm -rf "$R"; git -c "$(auth)" clone -q --depth 1 "$PUSH" "$R" || { log "$id: 結果の置き場を取れない"; exit 0; }
  git -C "$R" checkout -q -B main                 # 作ったばかりの空のリポジトリでも始められる
  mkdir -p "$R/results"; cp "$W/$id.age" "$R/results/"
  git -C "$R" add results && git -C "$R" -c user.name=magi-phone -c user.email=magi-phone@users.noreply.github.com commit -qm "phone: $id rc=$rc"
  for i in 1 2 3 4; do git -C "$R" -c "$(auth)" push -q origin HEAD:main && break; sleep $((i*10)); git -C "$R" -c "$(auth)" pull -q --rebase origin main; done \
    || { log "$id: 結果を送れない"; exit 0; }
  touch "$H/done/$id"; rm -rf "$W"
  log "$id: 終わり rc=$rc $((end-start)) 秒"
  exit 0                            # 1 回に 1 つ。次は次の予約で
done
log "仕事なし"

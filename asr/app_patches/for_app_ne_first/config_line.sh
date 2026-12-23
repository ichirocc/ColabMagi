# パッチを当てたあとに、アプリのリポジトリの一番上で動かす: ログに出す設定の一覧（Global.java の config の行）に、新しい切り替えを足す。
# この一覧は版ごとに変わる長い 1 行で、パッチに入れると次の版ですぐ当たらなくなるため、分けてある。入れ忘れると FlagDefaultsTest が落ちる。
set -e
f=app/src/main/java/nie/translator/rtranslator/Global.java
grep -q '"parakeetNeFirstDual"' $f || sed -i 's/"parakeetNe", /"parakeetNe", "parakeetNeFirstDual", /' $f
[ "$(grep -o '"parakeetNeFirstDual"' $f | wc -l)" = 1 ] && echo '設定の一覧に足しました'

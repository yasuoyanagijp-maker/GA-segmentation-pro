#!/bin/bash
# 公証（Apple notary）は使いません。この Mac 上で:
#   1. xattr -cr … Gatekeeper の隔離属性を外す
#   2. codesign --sign - … アドホック再署名（Hardened Runtime なし）
#   3. 本体を Application Support へ置き、Applications には
#      この Mac で作った起動用 .app を置く（Finder のダブルクリック用）
# 右クリック →「開く」で実行してください。

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
GREEN='\033[0;32m'; YELLOW='\033[1;33m'; RED='\033[0;31m'; NC='\033[0m'

APPLICATIONS_DIR="${GA_APPLICATIONS_DIR:-/Applications}"
SUPPORT_ROOT="${GA_SUPPORT_DIR:-$HOME/Library/Application Support/GA Segmentation}"
LOG_DIR="${GA_LOG_DIR:-$HOME/Library/Logs}"

fail() {
    echo -e "${RED}[エラー]${NC} $1"
    if [[ "${GA_INSTALL_SKIP_OPEN:-}" != "1" ]]; then
        read -r -p "Enterキーで閉じる..."
    fi
    exit 1
}

echo ""
echo "GA Segmentation — インストーラー"
echo ""
echo -e "${YELLOW}[重要]${NC} 初回は「インストール.command」を"
echo "       右クリック →「開く」で実行してください。"
echo ""

shopt -s nullglob
apps=("${SCRIPT_DIR}"/*.app)
shopt -u nullglob

if [[ ${#apps[@]} -eq 0 ]]; then
    fail "同じフォルダに .app がありません。"
fi

copy_tree() {
    local src="$1" dest="$2"
    rm -rf "$dest"
    if command -v ditto >/dev/null 2>&1; then
        ditto --noqtn --norsrc "$src" "$dest"
    else
        mkdir -p "$(dirname "$dest")"
        cp -R "$src" "$dest"
    fi
}

strip_codesign_poison() {
    local app="$1"
    while IFS= read -r -d '' path; do
        rm -rf "$path"
    done < <(find "$app" \( -name '*.dist-info' -o -name '*.egg-info' -o -name '._*' \) -print0 2>/dev/null)
    if command -v dot_clean >/dev/null 2>&1; then
        dot_clean -m "$app" 2>/dev/null || true
    fi
}

sign_payload() {
    local app="$1"
    local f
    # Apple Silicon は Mach-O が未署名だと即座に殺す。内側から署名する。
    while IFS= read -r f; do
        [[ -z "$f" ]] && continue
        if file -b "$f" 2>/dev/null | grep -q 'Mach-O'; then
            codesign --force --sign - --timestamp=none "$f" || return 1
        fi
    done < <(find "$app" -type f | awk '{print gsub(/\//,"/"), $0}' | sort -nr | cut -d' ' -f2-)
    codesign --force --deep --sign - --timestamp=none "$app"
}

write_run_script() {
    local run_sh="$1"
    local exe="$2"
    local log_file="$3"
    local title="$4"
    local flet_view="${5:-}"
    cat > "$run_sh" <<EOF
#!/bin/bash
# このファイルはこの Mac のインストーラーが作ります（隔離属性なし）。
set -euo pipefail
EXE=$(printf '%q' "$exe")
LOG=$(printf '%q' "$log_file")
TITLE=$(printf '%q' "$title")
FLET_VIEW=$(printf '%q' "$flet_view")
WAIT="\${GA_LAUNCH_WAIT_SECS:-2}"
if [[ -d "\$FLET_VIEW" ]]; then
    export FLET_VIEW_PATH="\$FLET_VIEW"
fi
if [[ ! -e "\$EXE" ]]; then
    osascript -e "display dialog \"\$TITLE の本体が見つかりません。インストール.command を再実行してください。\" buttons {\"OK\"} default button 1 with icon stop" >/dev/null 2>&1 || true
    exit 1
fi
chmod +x "\$EXE" 2>/dev/null || true
mkdir -p "\$(dirname "\$LOG")"
{
    echo "=== \$(date) ==="
    echo "exe=\$EXE"
} >>"\$LOG"
"\$EXE" >>"\$LOG" 2>&1 &
pid=\$!
sleep "\$WAIT"
if ! kill -0 "\$pid" 2>/dev/null; then
    wait "\$pid" || true
    echo "process died within \${WAIT}s" >>"\$LOG"
    osascript -e "display dialog \"\$TITLE がすぐ終了しました。Finder では無反応に見えます。ターミナルで同じファイルを実行するか、ログを開いてください。\\n\\n\$LOG\" buttons {\"OK\"} default button 1 with icon stop" >/dev/null 2>&1 || true
    exit 1
fi
disown "\$pid" 2>/dev/null || true
exit 0
EOF
    chmod +x "$run_sh"
}

write_launcher_applescript() {
    local script_path="$1"
    local run_sh="$2"
    local title="$3"
    cat > "$script_path" <<EOF
set runSh to $(osascript_quote "$run_sh")
set appTitle to $(osascript_quote "$title")
try
	do shell script "chmod +x " & quoted form of runSh & " && " & quoted form of runSh
	display notification "アプリのウィンドウを開いています。初回は1分ほどかかることがあります。" with title appTitle sound name "Glass"
on error
	-- run.sh がすぐ終了したときは、そちらでダイアログを出している。
end try
EOF
}

osascript_quote() {
    local s="$1"
    s="${s//\\/\\\\}"
    s="${s//\"/\\\"}"
    printf '"%s"\n' "$s"
}

compile_launcher() {
    local launcher="$1"
    local run_sh="$2"
    local title="$3"
    local script
    script="$(mktemp "${TMPDIR:-/tmp}/ga_launcher.XXXXXX.applescript")"
    write_launcher_applescript "$script" "$run_sh" "$title"
    rm -rf "$launcher"
    if ! osacompile -o "$launcher" "$script"; then
        rm -f "$script"
        return 1
    fi
    rm -f "$script"
    xattr -cr "$launcher" 2>/dev/null || true
    codesign --force --sign - --timestamp=none "$launcher" 2>/dev/null || true
    if [[ -x /System/Library/Frameworks/CoreServices.framework/Frameworks/LaunchServices.framework/Support/lsregister ]]; then
        /System/Library/Frameworks/CoreServices.framework/Frameworks/LaunchServices.framework/Support/lsregister -f "$launcher" 2>/dev/null || true
    fi
    return 0
}

write_fallback_command() {
    local dest="$1"
    local run_sh="$2"
    cat > "$dest" <<EOF
#!/bin/bash
# このファイルはこの Mac のインストーラーが作ります。
exec $(printf '%q' "$run_sh")
EOF
    chmod +x "$dest"
    xattr -cr "$dest" 2>/dev/null || true
}

inner_exe() {
    local payload="$1"
    local stem="$2"
    local exe="$payload/Contents/MacOS/$stem"
    if [[ -e "$exe" ]]; then
        printf '%s\n' "$exe"
        return 0
    fi
    # PyInstaller 以外のバンドルでも、MacOS 直下の実行ファイルを拾う。
    local found
    found="$(find "$payload/Contents/MacOS" -maxdepth 1 -type f -perm -111 2>/dev/null | head -n 1 || true)"
    if [[ -n "$found" ]]; then
        printf '%s\n' "$found"
        return 0
    fi
    return 1
}

for APP_SRC in "${apps[@]}"; do
    APP_NAME="$(basename "$APP_SRC")"
    STEM="${APP_NAME%.app}"
    PAYLOAD="${SUPPORT_ROOT}/${APP_NAME}"
    STAGE_APP="${PAYLOAD}.installing"
    BACKUP_APP="${PAYLOAD}.previous"
    LAUNCHER="${APPLICATIONS_DIR}/${APP_NAME}"
    RUN_SH="${SUPPORT_ROOT}/${STEM}.run.sh"
    LOG_FILE="${LOG_DIR}/${STEM}.log"
    FALLBACK_CMD="${APPLICATIONS_DIR}/${STEM} 起動.command"

    echo "—— ${APP_NAME} ——"
    mkdir -p "$SUPPORT_ROOT" "$LOG_DIR" "$APPLICATIONS_DIR"

    echo -e "${GREEN}[1/5]${NC} セキュリティ属性をクリア中..."
    xattr -cr "$APP_SRC" 2>/dev/null || true

    echo -e "${GREEN}[2/5]${NC} 本体をこのMacへコピー中..."
    if ! copy_tree "$APP_SRC" "$STAGE_APP"; then
        rm -rf "$STAGE_APP"
        fail "コピーに失敗しました。今入っているアプリはそのままです。"
    fi
    FLET_SRC="$(cd "$(dirname "$APP_SRC")" && pwd)/flet-view"
    FLET_DEST="${SUPPORT_ROOT}/flet-view"
    if [[ -d "$FLET_SRC" ]]; then
        rm -rf "${FLET_DEST}.installing"
        if ! copy_tree "$FLET_SRC" "${FLET_DEST}.installing"; then
            rm -rf "${FLET_DEST}.installing"
            fail "画面部品（flet-view）のコピーに失敗しました。"
        fi
        xattr -cr "${FLET_DEST}.installing" 2>/dev/null || true
        rm -rf "$FLET_DEST"
        mv "${FLET_DEST}.installing" "$FLET_DEST"
    fi

    echo -e "${GREEN}[3/5]${NC} このMac向けに再署名中（公証なし）..."
    xattr -cr "$STAGE_APP" 2>/dev/null || true
    strip_codesign_poison "$STAGE_APP"
    if ! sign_payload "$STAGE_APP"; then
        rm -rf "$STAGE_APP"
        fail "再署名に失敗したので、今入っているアプリはそのままです。"
    fi

    EXE="$(inner_exe "$STAGE_APP" "$STEM" || true)"
    if [[ -z "${EXE:-}" ]]; then
        rm -rf "$STAGE_APP"
        fail "実行ファイルが見つかりません。"
    fi
    chmod +x "$EXE" 2>/dev/null || true

    if [[ -d "$PAYLOAD" ]]; then
        rm -rf "$BACKUP_APP"
        if ! mv "$PAYLOAD" "$BACKUP_APP" || [[ -e "$PAYLOAD" ]]; then
            rm -rf "$STAGE_APP"
            fail "今の本体を退避できなかったので、置き換えませんでした。"
        fi
    fi
    if [[ -e "$PAYLOAD" ]]; then
        rm -rf "$STAGE_APP"
        fail "置き換え先が残っているので、中止しました。"
    fi
    if ! mv "$STAGE_APP" "$PAYLOAD" || [[ ! -d "$PAYLOAD" ]]; then
        rm -rf "$STAGE_APP"
        if [[ -d "$BACKUP_APP" && ! -e "$PAYLOAD" ]]; then
            mv "$BACKUP_APP" "$PAYLOAD"
        fi
        fail "置き換えに失敗しました。以前の本体を戻しました。"
    fi
    rm -rf "$BACKUP_APP"
    EXE="$(inner_exe "$PAYLOAD" "$STEM")"

    write_run_script "$RUN_SH" "$EXE" "$LOG_FILE" "$STEM" "$FLET_DEST"

    echo -e "${GREEN}[4/5]${NC} ダブルクリック用の起動アプリを作成中..."
    # 以前の配布では PyInstaller の .app 自体を Applications に置いていた。
    # Finder のダブルクリックは Launch Services 経由のため、隔離付き配布物は
    # 署名しても起動しないことがある。この Mac で作った起動用 .app に差し替える。
    write_fallback_command "$FALLBACK_CMD" "$RUN_SH"
    if compile_launcher "$LAUNCHER" "$RUN_SH" "$STEM"; then
        echo "       Applications に起動用アプリを置きました。"
        echo "       アイコンが無反応なときは「${STEM} 起動.command」を右クリック →「開く」。"
    else
        echo -e "${YELLOW}[確認]${NC} 起動用アプリを作れなかったので、起動用コマンドだけ置きます。"
        rm -rf "$LAUNCHER"
        echo "       ${FALLBACK_CMD}"
        echo "       右クリック →「開く」で起動してください。"
    fi

    echo -e "${GREEN}[5/5]${NC} アプリを起動中..."
    if [[ "${GA_INSTALL_SKIP_OPEN:-}" == "1" ]]; then
        echo "       （テストのため起動は省略）"
    else
        if ! "$RUN_SH"; then
            echo -e "${YELLOW}[確認]${NC} 自動起動に失敗しました。ログ: ${LOG_FILE}"
            tail -n 30 "$LOG_FILE" 2>/dev/null || true
            echo "       「${STEM} 起動.command」を右クリック →「開く」を試してください。"
        else
            echo "       初回はウィンドウが開くまで1分ほどかかることがあります。"
            echo "       ログ: ${LOG_FILE}"
        fi
    fi
    echo ""
done

echo "インストール完了"
echo "次回以降は Applications フォルダのアイコンをダブルクリックしてください。"
echo "本体の置き場所: ${SUPPORT_ROOT}"
echo ""
if [[ "${GA_INSTALL_SKIP_OPEN:-}" != "1" ]]; then
    read -r -p "Enterキーで閉じる..."
fi

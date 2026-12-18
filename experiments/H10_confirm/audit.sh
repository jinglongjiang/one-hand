set -euo pipefail
cd "$(dirname "$0")"/../../..
opts=(-g '!**/social-world/src/CMakeLists.txt' -g '!**/full-ego-s105-eval/full-ego-s105-eval' -g '!**/full-groupcs-s102-eval/full-groupcs-s102-eval' -g '!**/full-groupcs-s101-eval/full-groupcs-s101-eval' --hidden --no-ignore -L -g '!**/.git/**' -g '!**/venv*/**' -g '!**/site-packages/**' -g '!**/H10/**' -g '!**/__pycache__/**')
rx="circle_r5_h8|circle_r7_h15|square_w12_h15|square_w8_h12|mixed_r5_w12_h10|circle_crossing['\" ]*, *(8, *5|15, *7)\\b|square_crossing['\" ]*, *(15, *4, *12|12, *4, *8)\\b|mixed['\" ]*, *10, *5, *12\\b|((test_)?case(_id|_start|_end|_stop|s|_range|_offset)?|range\\(\s*[0-9]{1,4}\s*,|range\\()[\\x22' :=,(\x5b_-]{0,12}(2[0-4][0-9]{2}|2500)\\b|[0-9]{1,4}[:-](2499|2500)\\b|(circle_radius|square_width)[\\x22' :=]{1,8}(5|7|8|12)\\b"
printf '%s\n' 'Preflight positive controls'
printf '%s\n' '{"case_id": 2472}' 'test_case=2000' 'circle_r5_h8' 'square_w8_h12' 'range(0, 2500)' | rg -o "$rx" | awk '{print} END{if(NR!=5)exit 1}'
files=$(mktemp -p p0/H10/confirm audit-list-XXXX)
rg --files -0 "${opts[@]}" -g '*.{json,jsonl,csv,yaml,yml,log,config,py,sh,console,txt,tsv,out,ini,toml,cfg}' . 2> "$files.err" > "$files" || test $? = 2
if grep -vE 'File system loop found: .*full-(ego-s105|groupcs-s10[12])-eval/|social-world/src/CMakeLists.txt:' "$files.err"; then exit 1; fi
tr '\0' '\n' < "$files" | awk '/cases.jsonl$/{k++} /circle_r5_h8|circle_r7_h15|square_w12_h15|square_w8_h12|mixed_r5_w12_h10|[\/-]2[0-4][0-9][0-9]-(2[0-9][0-9][0-9]|3000)\// {print} END{print NR,"files",k,"cases.jsonl"}'
export rx
xargs -0 -n 3000 bash -c 'nice -n 19 rg -j1 -o --stats "$rx" "$@" || test $? = 1' _ < "$files"

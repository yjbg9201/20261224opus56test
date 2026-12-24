"""テスト用の USI エンジン。局面を指す position コマンドごとに、台本どおりの応答を返す.

引数の JSON ファイル: {"options": [...], "script": {"<position の引数>": [行, ...]}, "default": [行, ...]}
応答の行に書ける特別な命令: "@crash"（異常終了）/ "@hang"（以後無応答）/ "@wait_stop"（stop を待つ）/
"@crash_once <印のファイル>"（1回目だけ異常終了）
"""

import json
import os
import sys


def say(line):
    print(line, flush=True)


def main():
    config = json.load(open(sys.argv[1], encoding="utf-8"))
    received = open(sys.argv[1] + ".received", "a", encoding="utf-8")
    position = ""
    for line in sys.stdin:
        line = line.strip()
        print(line, file=received, flush=True)
        if line == "usi":
            say("id name Fake Engine")
            for option in config.get("options", []):
                say(option)
            say("usiok")
        elif line == "isready":
            say("readyok")
        elif line.startswith("position "):
            position = line.removeprefix("position ")
        elif line.startswith("go"):
            for reply in config.get("script", {}).get(position, config.get("default", [])):
                if reply == "@crash":
                    os._exit(3)
                elif reply.startswith("@crash_once "):
                    marker = reply.split(" ", 1)[1]
                    if not os.path.exists(marker):
                        open(marker, "w").close()
                        os._exit(3)
                elif reply == "@hang":
                    while True:
                        sys.stdin.readline() or os._exit(0)
                elif reply == "@wait_stop":
                    while sys.stdin.readline().strip() != "stop":
                        pass
                    print("stop", file=received, flush=True)
                else:
                    say(reply)
        elif line == "quit":
            return


main()

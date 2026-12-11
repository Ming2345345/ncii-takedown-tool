#!/usr/bin/env python3
"""Transport files and commands through the user's existing Orca SSH terminal."""
import argparse
import base64
import json
from pathlib import Path
import shlex
import subprocess
import sys
import time
import uuid
import zlib

sys.path.insert(0, str(Path(__file__).resolve().parent))
import local_config

HANDLE = local_config.get("ORCA_REMOTE_TERMINAL")


def call(*args):
    result = subprocess.run(["orca", "terminal", *args, "--json"],
                            capture_output=True, text=True, check=True)
    data = json.loads(result.stdout)
    if not data.get("ok"):
        raise RuntimeError(data)
    return data["result"]


def send(command):
    result = call("send", "--terminal", HANDLE, "--text", command, "--enter")
    print(json.dumps({"accepted": result["send"]["accepted"]}))


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="action", required=True)
    s = sub.add_parser("send")
    s.add_argument("command")
    u = sub.add_parser("upload")
    u.add_argument("local")
    u.add_argument("remote", help="Path relative to remote home")
    r = sub.add_parser("read")
    r.add_argument("--cursor", default="0")
    r.add_argument("--save")
    f = sub.add_parser("pull")
    f.add_argument("remote", help="Path relative to remote home")
    f.add_argument("local")
    a = p.parse_args()
    if not HANDLE:
        p.error("請用環境變數或 local_config.env 設定 ORCA_REMOTE_TERMINAL（orca terminal list 可查）")
    if a.action == "send":
        send(a.command)
    elif a.action == "upload":
        payload = base64.b64encode(zlib.compress(Path(a.local).read_bytes())).decode()
        code = ("import base64,zlib; from pathlib import Path; "
                f"p=Path.home()/{a.remote!r}; p.parent.mkdir(parents=True,exist_ok=True); "
                f"p.write_bytes(zlib.decompress(base64.b64decode({payload!r}))); "
                "print('UPLOADED',p)")
        send("python3 -B -c " + shlex.quote(code))
    elif a.action == "pull":
        content = bytearray()
        # Bound each response so terminal history cannot discard the transfer header.
        while True:
            token = uuid.uuid4().hex
            begin, end = "FILE_BEGIN_" + token, "FILE_END_" + token
            initial = call("read", "--terminal", HANDLE, "--limit", "1")["terminal"]
            cursor = initial["latestCursor"]
            code = ("import base64,zlib; from pathlib import Path; "
                    f"f=(Path.home()/{a.remote!r}).open('rb'); f.seek({len(content)}); block=f.read(65536); f.close(); "
                    "payload=base64.b64encode(zlib.compress(block)).decode(); "
                    f"print({begin!r}); print('\\n'.join(payload[i:i+120] for i in range(0,len(payload),120))); print({end!r})")
            send("python3 -B -c " + shlex.quote(code))
            lines = []
            for _ in range(50):
                result = call("read", "--terminal", HANDLE, "--cursor", cursor, "--limit", "500")["terminal"]
                cursor = result["nextCursor"]
                lines.extend(result["tail"])
                if begin in lines and end in lines:
                    first, last = lines.index(begin), lines.index(end)
                    payload = "".join(lines[first + 1:last])
                    block = zlib.decompress(base64.b64decode(payload))
                    content.extend(block)
                    break
                time.sleep(0.2)
            else:
                raise RuntimeError("No complete file transfer received; inspect terminal without resending")
            if len(block) < 65536:
                break
        target = Path(a.local)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(content)
        print(json.dumps({"saved": str(target), "bytes": len(content)}))
    else:
        result = call("read", "--terminal", HANDLE, "--cursor", a.cursor, "--limit", "500")
        terminal = result["terminal"]
        lines = terminal["tail"]
        # Suppress echoed transport payloads; preserve actual program output.
        text = "\n".join(line for line in lines if "base64.b64decode(" not in line and len(line) < 600)
        if a.save:
            Path(a.save).write_text(text)
        print(text)
        print("NEXT_CURSOR=" + terminal["nextCursor"])


if __name__ == "__main__":
    main()

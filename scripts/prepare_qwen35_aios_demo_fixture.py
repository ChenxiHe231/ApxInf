#!/usr/bin/env python3
"""Restore the pinned AIOS demo's simulated IVI and actual-news handoff.

Only operates on an explicitly labelled simulation container. This prepares
tool fixtures; it never calls a language model or sends an external message.
Call `init` after AIOS startup, then `news --response FILE` with the actual
/v1/process news response before the Feishu scenario. Never fabricate news.
"""
import argparse
import hashlib
import json
import re
import subprocess
from pathlib import Path


def docker_json(context, container, code, payload):
    result = subprocess.run(
        ["docker", "--context", context, "exec", "-i", container,
         "python3", "-c", code],
        input=json.dumps(payload), text=True, capture_output=True, check=True,
        timeout=45,
    )
    return json.loads(result.stdout)


def require_simulation(context, container):
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", container):
        raise ValueError("invalid container name")
    raw = subprocess.check_output(
        ["docker", "--context", context, "inspect", "--format",
         "{{json .Config.Labels}}", container], text=True,
    )
    labels = json.loads(raw) or {}
    if labels.get("apxinf.aios-demo-simulation") != "1":
        raise ValueError("container is not labelled for demo simulation; "
                         "launch with AIOS_DEMO_SIMULATION=1")


INIT = r'''
import json,pathlib,subprocess,time,os
root=pathlib.Path('/opt/aios-prec'); log=root/'detailed/fixture-ivi.log'
pidfile=root/'detailed/fixture-ivi.pid'; log.parent.mkdir(parents=True,exist_ok=True)
pid=int(pidfile.read_text()) if pidfile.exists() else None
alive=False
if pid:
    try:
        alive=b'/opt/aios-prec/fake_ivi.py' in pathlib.Path('/proc',str(pid),'cmdline').read_bytes()
    except FileNotFoundError:
        pass
if not alive:
    with log.open('w') as out:
        child=subprocess.Popen(['python3',str(root/'fake_ivi.py'),
            '--device-id','1001','--log',str(root/'detailed/ivi.rpc.jsonl')],
            stdin=subprocess.DEVNULL,stdout=out,stderr=subprocess.STDOUT,
            start_new_session=True)
    pid=child.pid; pidfile.write_text(str(pid))
deadline=time.monotonic()+25
while 'register ack:' not in log.read_text():
    if time.monotonic()>deadline:
        raise RuntimeError('simulated IVI did not register; inspect fixture-ivi.log')
    time.sleep(.2)
print(json.dumps(dict(phase='init',registered=True,simulated=True,pid=pid,
    physical_actions_executed=False)))
'''

NEWS = r'''
import json,pathlib,sys,hashlib
p=json.load(sys.stdin); reply=p['reply']; path=pathlib.Path('/opt/aios-prec/news_to_forward.txt')
# Preserve the original capture.py suite driver's readiness rule.
ready=len(reply)>=45 and not reply.startswith('抱歉') and '无法获取' not in reply
if ready:
    path.write_text(reply,encoding='utf-8')
else:
    path.unlink(missing_ok=True)
print(json.dumps(dict(phase='news',ready=ready,simulated=True,
    reply_sha256=hashlib.sha256(reply.encode()).hexdigest(),
    source_response_sha256=p['source_sha256'],
    model_output_replaced=False,external_messages_sent=0)))
'''


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=["init", "news"])
    parser.add_argument("--container", required=True)
    parser.add_argument("--docker-context", default="colima-aios-x86")
    parser.add_argument("--response", type=Path,
                        help="Actual /v1/process JSON response for the news turn")
    args = parser.parse_args()
    if args.phase == "news" and args.response is None:
        parser.error("news requires --response with the actual model response")
    require_simulation(args.docker_context, args.container)
    payload = {}
    if args.phase == "news":
        raw = args.response.read_bytes()
        response = json.loads(raw)
        reply = response.get("reply_text")
        if not isinstance(reply, str):
            raise ValueError("response must contain a string reply_text")
        payload = {"reply": reply, "source_sha256": hashlib.sha256(raw).hexdigest()}
    result = docker_json(args.docker_context, args.container,
                         INIT if args.phase == "init" else NEWS, payload)
    print(json.dumps(result, ensure_ascii=False))
    return 0 if result.get("registered", result.get("ready", False)) else 2


if __name__ == "__main__":
    raise SystemExit(main())

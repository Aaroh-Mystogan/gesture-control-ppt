import sys, evaluate_own as E
ss={s["id"]:s for s in E.find_sessions("rec_web")}
for sid in sys.argv[1:]:
    t,P=E.landmarks(ss[sid],"own_data/landmarks_cache"); print(sid,len(t),flush=True)

import sys, itertools
sys.path.insert(0, "/workspace/balatro/engine-py/python")
import balatro_env as be

KING,TWO,THREE = 13,2,3
hand = [(TWO,"none","spades"),(THREE,"none","hearts")] + [(KING,"steel","spades") for _ in range(6)]

def make(jk):
    env = be.BalatroEnv({"stake":8,"unlock_mode":"full"})
    env.reset("BCHAIN01"); env.step({"type":0}); env.debug_build(jk, hand)
    return env

def best_immediate_play(env):
    """max single-hand score over all legal plays, WITHOUT repositioning."""
    st = env.clone_state(); best=0.0
    for k in range(1,6):
        for c in itertools.combinations(range(8),k):
            env.restore_state(st)
            try: _,_,_,_,_,info = env.step({"type":2,"cards":list(c)})
            except: continue
            best=max(best, info.get("last_play",{}).get("score",0.0))
    env.restore_state(st); return best

def best_with_one_move(env):
    """depth-2: try every legal MoveJoker, then best play. Models a search
    that looks one building-action ahead."""
    st = env.clone_state(); best=0.0
    # enumerate MoveJoker(index->to) from the mask
    n_j = 3
    for i in range(n_j):
        for to in range(n_j):
            if i==to: continue
            env.restore_state(st)
            try: env.step({"type":7,"index":i,"to":to})   # move_joker
            except: continue
            best=max(best, best_immediate_play(env))
    env.restore_state(st); return best

rungs = {
 "R0 positioned  [Mime,Blueprint,Baron]": ["j_mime","j_blueprint","j_baron"],
 "R1 mis-ordered [Baron,Mime,Blueprint]": ["j_baron","j_mime","j_blueprint"],
 "R1b mis-ordered[Blueprint,Mime,Baron]": ["j_blueprint","j_mime","j_baron"],
}
for label, jk in rungs.items():
    env = make(jk)
    imm = best_immediate_play(env)
    mv  = best_with_one_move(env)
    tag_imm = "CLEARS" if imm>=1e6 else "below"
    tag_mv  = "CLEARS" if mv>=1e6 else "below"
    print(f"{label}\n    no-reposition best = {imm:.3e} ({tag_imm} 1e6)"
          f"   |  +1 MoveJoker best = {mv:.3e} ({tag_mv} 1e6)")

-- Every snapshot of a replay, loaded the way the player loads it, must give each card the center-config keys that
-- Steamodded's set_ability would have given it (a booster's `choose`: its tooltip crashed in the shipped game on a pack
-- restored from a vanilla-built snapshot). Usage (from tools/headless_oracle): luajit ../../replay_mod/dev/t_snap_config.lua BASE NAME
local Env = dofile((os.getenv("REPLAY_MOD") or "../../replay_mod") .. "/dev/headless_env.lua")
local base, name = arg[1], arg[2]
local RM = Env.load_mod(base, {})
local r = assert(RM.store.load(name))
-- (not pack_cards: a pack open in the snapshot is re-opened by the load, its cards made anew by set_ability, vanilla here)
local areas = { "shop_booster", "shop_jokers", "shop_vouchers", "jokers", "consumeables" }
local n, boosters, bad = 0, 0, 0
for _, k in ipairs(RM.store.snapshot_indices(r)) do
  local text = RM.store.read_snapshot(r, k)
  if text then
    assert(RM.moves.load_snapshot_text(text))
    for _ = 1, 30 do Env.frame(0.1) end
    n = n + 1
    for _, a in ipairs(areas) do
      local area = G[a]
      for _, c in ipairs(area and area.cards or {}) do
        local cfg = c.config and c.config.center and c.config.center.config or {}
        for key, _ in pairs(cfg) do
          if key ~= "bonus" and c.ability[key] == nil then
            bad = bad + 1
            print(("FAIL snapshot %d %s %s: ability.%s missing"):format(k, a, c.config.center.key, key))
          end
        end
        if c.ability.set == "Booster" then boosters = boosters + 1 end
      end
    end
  end
end
print(("%s: %d snapshots loaded, %d booster cards seen, %d missing center-config keys"):format(name, n, boosters, bad))
os.exit(bad == 0 and n > 0 and boosters > 0 and 0 or 1)

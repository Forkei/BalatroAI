# Replay Viewer for Balatro

Watch Balatro runs played back inside the game itself: your own runs, and runs other people (or an AI) recorded.

* **It records your runs while you play.** Nothing to press. Every run you start is saved as a replay.
* **It plays replays in the real game.** The game does all the drawing and all the scoring, so what you see is the
  real thing, with a strip on top that says in words what is being done, and a timeline at the bottom with the antes,
  the key moments (boss blinds, big hands, jokers bought and sold, close calls, the end) and the playhead.
* **Controls like a video player**: pause, step one move forward or back, speed from x0.5 to x16, jump to the next
  key moment, click anywhere on the timeline to jump there.

It is a [Steamodded](https://github.com/Steamodded/smods) mod. It does not change how the game plays: the recorder
only watches, and while a replay runs your profile, unlocks and saved run are left alone.

## Install

1. You need Balatro (Steam, version 1.0.1o) with **Steamodded** and the **lovely** injector installed (follow
   their instructions; most other Balatro mods need the same two things).
2. Download the mod (a zip with a folder called `BalatroReplay`) and put that folder into your mods folder:
   `%AppData%\Balatro\Mods\` (type that into the Explorer address bar). You should end up with
   `...\Mods\BalatroReplay\main.lua`.
3. Start the game. The main menu now shows `Replays: F8` in the lower left corner. The mod also appears in
   the **Mods** list as *Replay Viewer*.

## Using it

**Recording** is on by default. Play as usual; when a run ends (or you leave it) it is written to your replay folder.
A run you leave through the main menu is saved as "abandoned", a run that ends in defeat as "lost", and a
run in which you beat the ante 8 boss as "won". Runs of fewer than one move are not kept. To switch recording
off: **Mods > Replay Viewer > Config**.

**Watching**: on the main menu press **F8** (or Mods > Replay Viewer > Config > Open the replay list). Choose a
replay with Up / Down and press **Enter** (or double click it). The game starts that run and plays it.

| Key / mouse | What it does |
| --- | --- |
| Space | pause / play |
| Right / Left | one move forward / back (paused or playing) |
| Up / Down | faster / slower (x0.5 ... x16) |
| `.` or `]`  /  `,` or `[` | next / previous key moment |
| click or drag on the timeline | jump to that move |
| Home / End | start / end of the run |
| H | hide / show the overlay |
| K | hide / show the line of key help |
| Esc | leave the replay (back to the replay list) |

While a replay plays the game is **view only**: you cannot play cards or buy things in it. You can still open the
deck view and the Run Info (while paused), and hover cards to read them. If you change something anyway (for example
by dragging a card), the viewer notices before the next move and puts the position back
("restored" appears for a moment).

In the replay list: Up / Down choose, Enter play, **O** opens the replay folder in the file explorer, **Delete** (press
it twice) removes a replay, Esc closes.

## Where replays are saved, and how to share one

Replays live in the game's save folder, in `%AppData%\Balatro\BalatroReplays\`. Every replay is one folder:

```
BalatroReplays\20261126-143012_ABCD1234\
    replay.json        the moves, in words, with a check value of the position after each move
    snaps\s0000.jkr ...  the game's own save data at the start of the run, every blind, every shop and every few moves
```

The folder is named after the time the run started and its seed.

**To share a replay**: zip that folder (the whole folder, with `snaps` inside) and send the zip. **To watch a replay you
were sent**: unzip it so that the replay folder sits inside `%AppData%\Balatro\BalatroReplays\`, then open the list
(F8). A replay from an AI run (this project's `balatro-replay/2` format) works the same way.

## How it keeps a replay exact

A replay does not store video. It stores what was done (play these cards, buy that joker, reroll) and plays it again
through the game's own functions, on the same seed, so the same cards come up and the same scores come out. After
every move the viewer checks a short code of the whole position (cards in hand and their order, jokers and their
order, money, score, shop, the random number state ...) against the recorded one. If something ever differs, it
loads the nearest saved position from the `snaps` folder and carries on; a small notice says "resynced".

## Known limits

* **Same game, same mods.** A replay is only exact on the game version and with the mods it was recorded with (it is
  stored in the replay). Mods that add jokers, decks or other cards change the shops, and a replay recorded with them
  will drift without them. The viewer says so when it has to resync; the snapshots keep it on track as long as
  they load.
* **Your unlocks.** The shops of a run depend on which jokers and vouchers you have unlocked. While a replay plays, the
  viewer sets your unlocks in memory to those of the recording (this project's AI replays use a profile with nothing
  unlocked), and puts yours back when it ends. Nothing is written to your profile.
* **Runs from Continue, and challenge runs** are recorded from the position where you picked them up (they replay from
  their first snapshot, not from the seed).
* **Only runs started after the mod is installed** are recorded. A run that the game crashes in is lost back to its
  last write (written at every blind and shop).
* **Game pad**: the pad's action buttons are blocked during a replay, but the viewer's controls need a keyboard.
* **Esc** leaves the replay even when a game menu is open on top of it.
* **Speed x16** with very slow computers can fall behind the animations; the viewer waits for them.
* Not in this version: video export, editing a replay, replaying from the middle on a different seed.
* The text for jokers and cards in the strip comes from the game's own names, in the language you are using.

## What is in the mod

Only code (Lua) written for this mod, no art, no sound, no fonts and no game files. It calls the game's functions at
run time, and borrows the game's own font through the game. The folder `dev` holds the tests and tools of the
developers and is not needed to play. Run `python dev/check_no_game_files.py` to check that the folder holds nothing
copied from the game.

The recorded moves use the function names this project's replay files use (`play`, `discard`, `buy` ...); the mod
applies them itself, with the game's own button functions. It uses no code of other Balatro mods; Steamodded is only
what loads it.

Balatro is made by LocalThunk and published by Playstack. This mod is unofficial and not affiliated with them.

## Developers: the tests

All of these run without the game window, on the real game logic under standalone LuaJIT (the headless harness of the
lab, `tools/headless_oracle`); see `dev/`:

* `t_play.lua` replays a recorded run and counts the moves whose position code equals the recorded one;
* `t_heal.lua` seeks, steps back, tampers with the game and checks the viewer heals itself from snapshots;
* `t_record.lua` lets a simulated person play whole runs through the game's button functions with the recorder on and
  off (same positions), then replays what was recorded (same positions again);
* `t_main.lua` loads `main.lua` with a stand-in for Steamodded and drives it through the installed keyboard hooks;
* `t_moments.lua` checks the key-moment code against this project's Python one.

## License

MIT, see `LICENSE`.

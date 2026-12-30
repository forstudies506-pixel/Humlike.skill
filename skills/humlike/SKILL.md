---
name: humlike
description: Draws believable people from one line of plain words, with correct face, hands, hips and legs, as an oil painting, comic cover, comic strip, ink, flat poster, art nouveau, magazine cover, film poster or marble statue. Use it for any original adult hero, villain, warrior, worker, wizard, game or story character, portrait or poster figure, when a drawn body looks stiff or wrong, or when the user says humlike.
---

# humlike

One command builds the body, corrects the pose, dresses, lights, paints and checks it:

```bash
mkdir -p job && cd job && python3 SKILL_FOLDER/scripts/humlike.py draw 'WORDS "TITLE" "Short line."'
```

It takes 3 to 6 minutes, so set a 10 minute timeout. Pick WORDS from the request, in any order, commas between; leave out what does not matter.

- **Who:** man, woman, age, `178cm`; slim athletic heroic stocky heavy; small or full bust; pale to deep skin; african asian european indian
- **Head:** strong, lean, soft or round face; calm kind determined fierce smirk sad surprised; `green eyes`; short crew long curly afro tied swept windswept bald hair; stubble, short, full or long beard
- **Pose:** standing, hands on hips, power stance, walking, foot on rock, presenting, sitting on a stool / rock / throne, leaning forward; left or right hand raised, pointing, on hip, offering, fist, open
- **Wears, colour first:** shirt tshirt vest jumper coat robe dress; trousers, loose trousers, shorts; boots shoes barefoot; cape scarf gloves hat, pointed hat, headband
- **Carries:** suit of armour, sword, spear, harpoon, staff, horns
- **Look:** oil comic strip ink flat nouveau cover film marble; storm sunset dawn day night fire; portrait, half; big (print size)

`'woman 35 heroic 174cm, dark skin, black curly hair, determined, hands on hips, crimson vest, navy cape, black boots, comic, sunset "CAPTAIN AMA" "Hold the harbour!"'`

Then open **only `look.png`**: the whole picture plus face, hands, hips, knees and feet enlarged. `finished.png` is large; send it without opening it.

If something is off, name just that: `humlike.py fix 'left hand open, brown boots'` redraws only what it touches; `fix 'ink'` shows the same scene in another style within a minute. Exact settings work too: `pose.neck=(10,0,5)`. `STILL WRONG` names a fault it could not repair. `ignored words` were not understood.

Keep characters original, adult and clothed. For a known character or a real person's likeness, say so in a line and offer an original one instead.

Read more only when you need it: `references/parts.md` when the user says a body part is wrong; `references/engine.md` for exact settings, or wings, tools and other props; `references/styles.md` to tune a style. If there is no shell or GitHub cannot be reached, draw by hand from `references/parts.md`.

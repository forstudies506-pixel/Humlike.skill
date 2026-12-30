# humlike

A Claude skill that draws believable people from one line of plain words. It builds the body in 3D, corrects the pose, dresses and lights it, paints it in the style you ask for, then checks its own work.

![Comic, magazine cover, film poster and ink](images/styles-1.jpg)
![Comic strip, art nouveau, marble and oil](images/styles-2.jpg)

Every character here is original and was drawn by the skill.

## Install

**Claude app:** download [`humlike.skill`](humlike.skill) and add it where you manage your skills.

**Claude Code:**

```bash
claude plugin marketplace add forstudies506-pixel/Humlike.skill
claude plugin install humlike@humlike
```

## Use

Ask Claude for a character:

> Use humlike to draw a heroic woman, 35, dark skin, black curly hair, hands on hips, crimson vest, navy cape, comic style, titled "CAPTAIN AMA"

Or run it yourself:

```bash
mkdir job && cd job
python3 ../skills/humlike/scripts/humlike.py draw 'man 28 athletic, short black hair, shirtless, red shorts, right fist raised, comic "IRON DOVE" "Ring the bell!"'
```

A picture takes about 3 to 5 minutes. You get `finished.png` and `look.png`, a small check sheet with the face, hands, hips, knees and feet enlarged.

To change one thing without starting again:

```bash
python3 ../skills/humlike/scripts/humlike.py fix 'left hand open, brown boots'
python3 ../skills/humlike/scripts/humlike.py fix 'ink'
```

## What it understands

| | |
| --- | --- |
| Who | man, woman, age, height, slim, athletic, heroic, stocky, heavy, skin tone |
| Head | face shape, mood, eye colour, hair, beard |
| Pose | standing, hands on hips, power stance, walking, sitting, pointing, fist, offering |
| Clothes | shirt, vest, jumper, coat, robe, dress, trousers, shorts, boots, cape, scarf, hat |
| Carries | suit of armour, sword, spear, harpoon, staff, horns |
| Styles | oil, comic, strip, ink, flat, nouveau, cover, film, marble |

It draws original adult characters, always clothed. It does not copy known characters or real people.

## Needs

- Python 3 and git
- Internet on the first run. It installs numpy, scipy, numba, pillow and opencv, and downloads the body data from GitHub.

## What is inside

- `skills/humlike/SKILL.md`: what Claude reads first
- `skills/humlike/scripts`: the drawing engine
- `skills/humlike/references`: notes on anatomy, posing, cloth, styles and past mistakes
- `skills/humlike/examples`: ready-made characters

## Known weak spots

- Dark clothes hide most of the chest shape
- Dresses can look like a top and a skirt
- The thumb of an armoured glove is not quite right

## Credits

- Body mesh and shape data: [MakeHuman](https://github.com/makehumancommunity/makehuman), assets released under CC0. They are downloaded on the first run and are not stored here.
- Fonts: Anton, Bangers, Comic Neue, Federo, Limelight, Londrina Solid, Playfair Display SC and Poiret One, under the SIL Open Font License. Their licences are in `skills/humlike/fonts/licenses`.

## License

[MIT](LICENSE). You can use, change and share it, as long as you keep the copyright notice. The fonts and the MakeHuman data keep their own licences, listed under Credits.

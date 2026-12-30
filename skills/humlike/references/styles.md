# Art styles

`humlike.py draw` picks the style from the word in the line and `fix 'film'` changes it. Colours that were asked for are kept in every style and only tinted. A face smaller than about a sixth of the page width is drawn, not hatched: clean skin, lines only at eyes, nostrils and mouth.

One finished scene can be drawn in nine ways, oil included. The body, pose and light stay the same; what changes is how light, line and colour are written down. Everything here comes from copying real works until the copy scored over 90%, measuring them, and then measuring the engine's own pictures against them.

## Pick the style from the prompt

| The user says | Style | Best pose and crop |
|---|---|---|
| comic, comic book, superhero cover, action | `comic` | low camera, one limb coming at the viewer, open silhouette |
| old comic, newspaper strip, Sunday page, vintage comic, speech bubble | `strip` | whole figure, calm and clear |
| ink, black and white, manga-like, engraving, pen drawing, book illustration | `ink` | portrait or half figure |
| street poster, screen print, bold, minimal, few colours | `flat` | bust, head large |
| art nouveau, decorative, tarot card, flowers, frame | `nouveau` | whole figure standing, long cape or dress |
| magazine cover, vintage cover, 1920s illustration | `cover` | three-quarter figure on white |
| film poster, movie poster, cinematic, epic | `film` | whole figure, plus a close-up job for the sky |
| statue, sculpture, marble, Greek, Roman, bust, monument | `marble` | weight on one leg; bust works too |
| painting, portrait, realistic, or nothing said | `oil` | anything |

If two fit, take the one that matches the use: a cover needs a title, a portrait does not. Any other style the user names (watercolour, pixel art, anime and so on) is not built in: say which of these is nearest, or change one with `--set`.

```bash
python3 $S/humlike.py style comic --title "HERO NAME" --tag "One short line!"
python3 $S/humlike.py style film  --title "HERO NAME" --tag "One short line." --portrait ../hero_face
python3 $S/humlike.py style every --title "HERO NAME"          # all of them, to compare
```

Or put it in the sheet, and `all` goes straight there: `style=dict(name='comic',title='HERO NAME',tag='One short line!')`.

It needs `light` and `colour` to have been run (and `paint` for `oil`). Titles take `|` for a line break. `--height` sets the size, `--place "(scale,x,y)"` moves the scene on the page (it is placed by itself otherwise), and `--set name=value` changes any setting in the first line of the style's function in `styles_ink.py` or `styles_poster.py`.

For `film`, make a second job folder with the same character and a close camera, and give it as `--portrait`. For `comic`, use a camera near knee height and check that both feet and the weapon tip are inside the frame.

## What the real works measure

Pictures scaled to 1100 pixels high. Colour is distance from grey, line width in pixels.

| | Newspaper comic (McCay 1908) | Ink (Pyle 1903) | Street poster (Lautrec 1892) | Art nouveau (Mucha 1897) | Cover (Leyendecker 1919) | Film poster (1924) | Plain oil painting from this engine |
|---|---|---|---|---|---|---|---|
| Solid black | 2% | 28% | 61% | 1% | 12% | 5% | 20% |
| Open light | 11% | 36% | 0% | 45% | 55% | 5% | **2%** |
| Colour strength | 24 | 3 | 30 | 28 | 7 | 17 | 9 |
| Number of colours | 38 | 7 | 13 | 34 | 9 | 19 | 15 |
| Usual line, thick line | 1.8, 3.6 | 1.8, 5.1 | 5.1, 10.9 | 1.8, 5.5 | 3.6, 12.7 | 2.5, 9.1 | 3.6, 9.5 |
| Amount of line | 5.9 | 9.5 | 1.6 | 8.1 | 3.0 | 1.5 | **1.2** |

The last column is the lesson. The engine's painting was well built but had almost no open light and very little line, so it looked finished but not designed. Every strong style commits: to black, to white, to line or to colour. None of them sits in the middle.

## How each one sees a figure

- **Comic.** Silhouette first: arms and legs leave the body so the pose reads as a black cut-out. Outline twice as heavy outside as inside, heavier on the shadow side. Three flat steps of colour, black shadows with feathered edges, one hot background. Heroes stand 8 to 8.5 heads tall; ordinary people 7 to 7.5.
- **Strip.** One even line, no black shadows, soft tints broken into dots. Everything is equally clear, background included.
- **Ink.** No outline is needed where light meets dark. Strokes follow the form and thin out towards the light. Lines must stay separate; if they touch, they turn to grey mud.
- **Flat poster.** The figure is one huge dark shape. Leave out all modelling. Five inks, one of them loud. The empty shape beside the figure matters as much as the figure.
- **Art nouveau.** A thick line round the whole figure, thin lines inside, pale colours close to each other, a ring behind the head, a border, lettering in its own panel. The outline runs in long curves.
- **Cover.** The figure is cut out on white paper. The page is the light. Slanting brush strokes laid side by side, not blended. One red.
- **Film poster.** Light comes from behind, so the edge glows and the front is quieter. Two colour families only, usually cool dark and warm light. Far things melt into one colour. Title in the lower fifth.
- **Marble.** No colour, so only form is left: hips and shoulders tilt opposite ways, the hip crease and the ribcage edge are deep, kneecaps are square, eyes are blank, hair is cut as separate locks with real grooves. Hollows are dark, crests are bright. One raking lamp from the side; light from the front flattens it.
- **Oil.** Soft and hard edges mixed. Give it open light on purpose: let the lightest planes reach near-white. `style oil` puts these touches on `painting.png`: lights opened, background quieter and darker near the figure, face sharpest, a thin dark accent where plates and folds overlap.

## Final touches, in order

1. Squint. Are there three clear groups: light, middle, dark? If all is middle, push one of them.
2. Fill the figure with black. Is the pose still readable?
3. Thicken the outside line, thin the inside ones.
4. Sharpen one place, the face or the hand that acts, and leave the rest softer.
5. Put the darkest dark next to the lightest light at the face.
6. Small, sharp accents last: catchlight, rivet, nostril, edge of an eyelid, lock of hair.
7. Lettering belongs to the picture: same line weight, same colours, never over the face.

## Comparing with a real work

When asked to match a style, measure rather than trust the eye: share of black, share of near-white, colour strength, number of colours, usual and thickest line. Fix the number that is furthest off, then look again. Three or four rounds are normal.

Copy only works that are free to copy (artist long dead, or marked public domain or CC0), and credit photographs of statues. For living artists, current comics and current films, learn the method and draw an original character with it. Do not reproduce their characters, covers, posters or title lettering. Do not put real people's names in a credit block.

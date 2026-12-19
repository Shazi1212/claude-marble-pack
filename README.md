# The MARBLES pack

Turn any photo into a picture made of 12,108 glass marbles, and watch them fall into place. One Python file, no image generator, no filter.

![A mountain photo rebuilt from marbles](example/mountains-marbles.png)

## Try it

You need Python 3 with numpy and pillow. For the video you also need ffmpeg.

```bash
pip install numpy pillow
python3 marble_portrait.py my-photo.jpg
```

That writes `my-photo-marbles.png` in a few seconds. For the falling version (24 s, 1080x1920, ready for a Reel or Short):

```bash
python3 marble_portrait.py my-photo.jpg --video
```

On a Mac, add `--face`: it finds the face, makes it fill the picture and gives the skin more colours of glass. This makes the biggest difference for people photos.

Add `--whole` with `--face` to keep the whole photo on the board (nothing cropped) while the face still gets the extra colours. Use a higher `--cols` (150 or more) so the face stays readable.

Options: `--cols 120` for more marbles across (sharper, slower), `--glass 12` for fewer colours of glass, `--seconds 15` for a shorter film. Portraits work best with the face in the middle of the photo: the script fills the board from the centre.

## How it works

1. The photo is cut to the board and softened to the size of one marble.
2. The board is packed like oranges in a crate: 84 marbles across, 145 rows.
3. Every place takes the colour of the photo under it, matched to 24 colours of glass. The glass colours are then corrected so a shaded marble, with the dark gaps around it, looks as bright as the photo did.
4. The marbles are dropped in an order where a marble only lands once the two under it are there, so the picture grows from the floor up, in hills.
5. Each marble falls with gravity and bounces twice before it rests.

Honest note: every marble knows its place before it falls. The picture is aimed, not found by chance.

## Want a different look?

Give the script to Claude Code and ask, for example: "add a soft tick sound for every marble that lands, higher for brighter colours", or "make the marbles pour in from the left".

MIT licence: use it, change it, share it.

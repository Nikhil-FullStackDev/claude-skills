# Claude skills

| Skill | What it does |
|---|---|
| [anime-character-3d](anime-character-3d) | **Anime character to 3D model**: builds a cel-shaded Blender model and .glb from a character sheet or illustration |
| [3d-character-animation](3d-character-animation) | **Anime video to 3D animation**: copies the motion of a clip onto a rigged character, writes moves from a description, and checks and repairs animations |

## Install
Copy the skill folders into `~/.claude/skills/` (Windows: `C:\Users\YOU\.claude\skills\`), then start a new Claude Code session.

## Needs
Blender 5.x and Python with numpy, scipy, pillow and opencv. Copying motion from a video also needs ffmpeg and torch.

## Licence
[MIT](LICENSE). The hand model is based on MakeHuman's base mesh (CC0). The licence does not cover characters owned by other people.

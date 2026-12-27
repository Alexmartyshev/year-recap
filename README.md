# Year recap: 2026 → 2027

![Four moments of the reel: a person beside the year 2026, a framed picture opening in front of him, photos flying over the sea, the year 2027](assets/preview.jpg)

A 13-second vertical reel of your year. You walk into a picture, about 100 of your photos and clips fly past, and 2026 rolls over to 2027. Claude makes it from your own files. No After Effects, no editing app.

## Make yours

1. Open [Claude](https://claude.ai) and start a new chat.
2. Add your main video and 30 to 50 photos and videos from your year. One message takes up to 20 files, so send several.
3. Paste this:

```
Make my year recap reel with the template from https://github.com/Alexmartyshev/year-recap
```

Claude puts it together in about 20 minutes and sends back a ready MP4, 1080×1920.

Your files stay in your own Claude chat. The template sends them nowhere.

## What to film for the main video

- You from behind, walking away from the camera towards something beautiful: a window, the sea, a street.
- Vertical, about 15 seconds, the phone stays still.
- Your whole figure is visible, no furniture in front of your legs.
- If you can, 2 more seconds of the same place without you.

No such video? A photo of you from behind works too.

## Make it your own

Ask in the same chat for other years, your own line instead of "A NEW BEGINNING", your music, other moments, or a 4:5 or 16:9 version.

## If something doesn't work

- **Claude can't run code or reach the internet.** In Claude open Settings › Capabilities, turn on "Create and edit files" (or "Code execution and file creation") and "Use the internet while making files", then start a new chat.
- **You reach a usage limit.** That can happen on the Free plan. When it resets, write "continue" in the same chat.

## По-русски

1. Открой [Claude](https://claude.ai) и начни новый чат.
2. Добавь главное видео и 30–50 фото и видео за год. В одно сообщение помещается до 20 файлов, остальное отправь следующими.
3. Вставь эту строку:

```
Сделай мой ролик года по шаблону https://github.com/Alexmartyshev/year-recap
```

Главное видео: тебя снимают со спины, ты уходишь от камеры туда, где красиво. Вертикально, около 15 секунд, телефон не двигается, ноги ничем не закрыты. Минут через 20 Claude пришлёт готовый MP4. Файлы остаются в твоём чате, шаблон никуда их не отправляет.

## For Claude

Clone this repository and follow `SKILL.md`. Everything is inside, both models included; only the Python packages come from PyPI.

```
git clone --depth 1 https://github.com/Alexmartyshev/year-recap
```

In Claude Code, clone it into `~/.claude/skills/year-recap` and it becomes a skill.

## Credits

Made by Alex Martyshev, [@iamalexmart](https://www.instagram.com/iamalexmart/), with Claude. Free to use for your own reels. The fonts and the two models have their own licences, listed in [assets/CREDITS.txt](assets/CREDITS.txt).

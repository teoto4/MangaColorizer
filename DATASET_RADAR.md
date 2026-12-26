# Данные для раскраски и мимики

## Что проверено

Собраны карточки 38 наборов на Hugging Face. Среди них есть копии, наборы без отдельных изображений, разметка и источники с ограниченным доступом. У шести репозиториев прочитаны реальные изображения из девяти файлов. В 1 316 записях 1 299 различных пар по SHA-256 исходных байтов. Пережатые и обрезанные копии такой метод пропускает.

| Источник | Проверено | Медиана ошибки яркости в шкале 0–255 | Медиана доли найденных границ | Вывод |
| --- | ---: | ---: | ---: | --- |
| [MichaelP84](https://huggingface.co/datasets/MichaelP84/manga-colorization-dataset) · часть 0 | 278 | 0,144 | 0,999 | One Piece |
| Та же коллекция · часть 21 | 277 | 0,147 | 1,000 | Hunter X Hunter |
| Та же коллекция · часть 42 | 277 | 0,141 | 0,999 | Shadows House |
| [Tiny](https://huggingface.co/datasets/MichaelP84/manga-colorization-dataset-tiny) | 16 | 0,152 | 0,999 | Все 16 уже встречались в первой части |
| [adipanda test](https://huggingface.co/datasets/adipanda/manga-colorization-test) | 3 | 0,117 | 0,999 | Одна пара уже встречалась |
| [SubMaroon](https://huggingface.co/datasets/SubMaroon/colormanga) | 431 | 0,106 | 0,998 | Низкая ошибка яркости у всех 431 |
| [ThiennNguyen](https://huggingface.co/datasets/ThiennNguyen/MangaColoring) | 14 | 17,173 | 0,789 | Полезен для проверки регистрации. Три пары с ошибкой ниже 2 |
| [Цвет по инструкции](https://huggingface.co/datasets/masterofaudio2077/manga-colorization-instructions) | 20 | 47,640 | 0,967 | В первой части есть заметная разница тонов при близкой геометрии |

**Решение.** В [карточке MichaelP84](https://huggingface.co/datasets/MichaelP84/manga-colorization-dataset/blob/a4f5be088cc1c47460f0bc07cafe8328e4ac8897/README.md) заявлены 11 920 строк. На проверенных 832 из трёх частей ошибка между чёрно-белым входом и обесцвеченным цветным ответом ниже 2 в каждой паре. Это согласуется с получением чёрно-белой картинки из цвета. Сам способ изготовления не установлен. На остальных 40 частях измерения не проводились. Набор полезен для проверки подбора цвета при уже известной яркости. В отдельную проверку нужны самостоятельная тушь, сетчатые тона и реальная печать. У [thekingperez](https://huggingface.co/datasets/thekingperez/manga-colorization-dataset) совпали SHA-256 всех 43 файлов Parquet. Считать его независимым источником нельзя.

У [набора с инструкциями](https://huggingface.co/datasets/masterofaudio2077/manga-colorization-instructions/blob/14979d35694d84d24f351d159c0c6ec8786d86fa/README.md) цветные ответы сгенерированы Qwen Image 2.1 Turbo. Инструкции составлены с доступом к целевому цвету. Для проверки автоматического подбора палитры их нужно скрывать. Согласие с генератором не подтверждает канонический цвет персонажа.

## Как повторить

Версии файлов, размеры и SHA-256 записаны в [study-research.json](study-research.json). Это список проверенных файлов, автоматической загрузки нет. Используйте отдельное окружение с библиотеками проекта и `pyarrow==21.0.0` для Parquet. Для ZIP достаточно среды проекта. Сопоставление ZIP идёт по одинаковому имени без расширения. Служебные файлы macOS пропускаются. Содержимое архива обрабатывается в памяти.

```powershell
python tools/audit_pairs.py first.parquet mid.parquet last.parquet submaroon.parquet aditest.parquet tiny.parquet instruct.parquet --zip thien-in.zip thien-out.zip --output audit.json
```

Длинная сторона уменьшается до 720 пикселей с сохранением пропорций. Цветной кадр приводится к размеру входа. Рассчитывается средняя абсолютная разница яркости OpenCV. Доля границ показывает, какая часть контуров Canny с порогами 70 и 150 на входе нашла контур в целевом изображении в пределах эллиптического ядра 5 × 5. Мера односторонняя и допускает лишние линии у цели. Страница с плотной штриховкой может дать высокий результат даже при ошибках. В Study дополнительно сравниваются направления градиентов до и после регистрации. Эти две метрики различаются.

## Другие источники и задачи

- [Исследование совмещения двух изданий, WACV 2025](https://openaccess.thecvf.com/content/WACV2025/papers/Golyadkin_Closing_the_Domain_Gap_in_Manga_Colorization_via_Aligned_Paired_WACV_2025_paper.pdf) даёт методику для реальных пар печати и цвета. Доступность полных исходных работ нужно проверять отдельно.
- [BasicPBC](https://github.com/ykdai/BasicPBC) и [R2R](https://github.com/liyingxuan1012/r2r-lineart-correspondence) интересны для переноса цвета между соответствующими областями. Переносимость на печатные страницы пока не измерена.
- [Anime Sketch Colorization Pair](https://huggingface.co/datasets/kwanwoo02/Anime_Sketch_Colorization_Pair) и [Kaggle](https://www.kaggle.com/datasets/ktaebum/anime-sketch-colorization-pair) стоит сверить на дубли и способ извлечения линий до обучения.
- [Manga109](https://manga109.github.io/manga109-project-website/en/), [позы](https://huggingface.co/datasets/AtsushiHashimoto/Manga109Pose_HA), [эмоции](https://huggingface.co/datasets/btlam/manga109_emotion), [разметка областей](https://huggingface.co/datasets/mayocream/manga109-segmentation) и [разметка панелей](https://huggingface.co/datasets/svjack/Manga_Panel_Layout) нужны для отдельных компонентов понимания.
- [Sana Manga Coloring](https://huggingface.co/masterofaudio2077/sana-manga-coloring) заслуживает отдельного сравнения по сохранению букв, линий, кожи и цвета костюмов. В этом опыте генератор не запускался.

Разделять обучение и проверку следует по произведениям, затем по главам и сценам с учётом дублей. Пары с пересечением с Input нельзя считать независимыми, пока не сверены страницы обучения. Требуется отдельная проверка условий на изображения, разметку и веса. Отсутствие лицензии и поле other не разрешают использование по умолчанию. Из этих шести наборов обучение не запускалось.

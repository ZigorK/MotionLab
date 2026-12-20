# Происхождение демонстрационных упражнений
The data used in this project was obtained from mocap.cs.cmu.edu. The database was created with funding from NSF EIA-0196217.

[CMU Graphics Lab](https://mocap.cs.cmu.edu/) разрешает включение данных в продукт, запрещает прямую перепродажу данных. [Условия](https://mocap.cs.cmu.edu/faqs.php). Публикуем только используемые проекции маркеров, без видео и идентифицирующих подписей.

* [14_01, boxing](https://mocap.cs.cmu.edu/search.php?subjectnumber=14&trinum=1). Фрагменты с выносом левой и правой кисти, ориентированным вдоль X. Метка базы общая. При выборе джеба сравнивается разгибание ведущей руки с выносом левой, при выборе кросса — задней с правой. Это примеры прямого движения в проекции. Тип удара, стойка и уровень исполнителя не подтверждены. Нет классификации удара или оценки контакта.
* [22_16 и 23_16, synchronized jumping jacks](https://mocap.cs.cmu.edu/search.php?subjectnumber=22&trinum=16). Файлы C3D совпадают по SHA-256, внутри две дорожки с общей шкалой 120 Гц. Возможен выбор каждой отдельно. A и B обозначают дорожки при импорте.

Извлечение — установить ezc3d==1.7.3 в окружение разработчика, скачать 14_01.c3d и 22_16.c3d из каталога subjects на сайте CMU и запустить python scripts/cmu_sport.py ПАПКА. Сверяются SHA-256 файлов, частота и границы. В cmu.json хранятся отсчёты [first,stop), начиная с нуля, проекция (X,−Z) в мм, псевдонимы маркеров по индексам MediaPipe. Координата запястья — середина пары WRA/WRB, ориентир таза — середина FWT/BWT. Маркеры на поверхности тела и оценки центров суставов по видео не тождественны. При анализе масштаб устраняется. Углы, границы фаз и реальные времена извлекаются тем же алгоритмом, что и для пользовательской записи. Допуски и веса находятся в catalog.py. Для серьёзной проверки замените пример согласованной с тренером записью с того же ракурса.

## Пример видео для самостоятельного запуска

[Jumping Jacks](https://commons.wikimedia.org/wiki/File:Jumping_Jacks-GcfADxQr0kI.webm), Paul Sandburg Fitness, [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/). Фрагмент с 5 по 11 секунду, уменьшен до 1280×720, перекодирован в VP9, звук удалён. Сценарий scripts/sport_sample.sh проверяет исходный файл и готовит sample.webm до упаковки. Это отдельное тестовое видео для демонстрации распознавания. Автор не проверял приложение и не выступает его представителем.

## Калистеника · sport-1.1

* Отжимания от пола. [Push Up Demonstration](https://www.dvidshub.net/video/283728/push-up-demonstration), Andrea Perez, Navy Personnel Command, 2013, DVIDS 283728, Public Domain. Использован боковой план [48,25 с, 51,4 с), 94 кадра [исходного файла](https://d34w7g4gy10iej.cloudfront.net/video/1303/DOD_100759035/DOD_100759035-720x406-800k.mp4) demo.mp4.
* Подтягивания. [PFT Prep - Perfect Pull Ups](https://www.dvidshub.net/video/877400/pft-prep-perfect-pull-ups), Symira Bostic, Marine Corps Air Station Cherry Point, 2023, DVIDS 877400, Public Domain. Фронтальный план [7,4 с, 13,4 с), 144 кадра [исходного файла](https://d34w7g4gy10iej.cloudfront.net/video/2303/DOD_109529938/DOD_109529938.mp4) pft.mp4.

[Условия DVIDS](https://www.dvidshub.net/about/copyright). The appearance of U.S. Department of Defense (DoD) visual information does not imply or constitute DoD endorsement.

Встроены только обезличенные координаты XY в пикселях и показатель видимости, полученные MediaPipe по реальным видео. Z обнулена. Нет звука, исходных изображений, подтверждения квалификации исполнителя или нормативного темпа. Время дано по PTS монтажа, скорость съёмки и возможное замедление отдельно не устанавливались. Для восстановления положите оба файла в отдельный каталог и выполните `python -m scripts.calisthenics КАТАЛОГ`. Скрипт проверяет SHA-256, пригодность кадров и наличие цикла до записи calisthenics.json. Результат детекции может меняться на другом оборудовании.

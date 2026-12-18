# Данные Дзена

Гусев Григорий Андреевич

[Исходный архив на Dropbox](https://www.dropbox.com/s/5ugsinj434yzmu6/zen_dataset.tar.gz?dl=0)

Во время подготовки работы исходная ссылка временно не работала. Я скачал архив отдельно из другого источника.

## Загрузка

Выполните команды из корня репозитория.

```bash
mkdir -p hw2/data
wget -O hw2/data/zen_dataset.tar.gz.part 'https://www.dropbox.com/s/5ugsinj434yzmu6/zen_dataset.tar.gz?dl=1' &&
  gzip -t hw2/data/zen_dataset.tar.gz.part &&
  mv hw2/data/zen_dataset.tar.gz.part hw2/data/zen_dataset.tar.gz
```

Команда `gzip -t` проверяет целостность скачанного файла. Если архив уже есть, достаточно положить его в `hw2/data/` под именем `zen_dataset.tar.gz`.

[Ноутбук](experiments.ipynb) читает `zen_dataset/user_ratings.gz` и `zen_dataset/item_meta.gz` прямо из архива.

## Распаковка по желанию

Для просмотра отдельных файлов можно распаковать архив из корня репозитория.

```bash
tar -xzf hw2/data/zen_dataset.tar.gz -C hw2/data
```

Файлы появятся в `hw2/data/zen_dataset/`. Для запуска ноутбука сохраните сам архив в `hw2/data/`.

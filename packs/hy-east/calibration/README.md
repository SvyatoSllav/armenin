# Калибровка пакета

Файлы `thresholds.json` и `native_vot.json` **не хранятся в git**: они выводятся
из корпуса носителей и зависят от версии распознавателя.

```bash
python -m scripts.calibrate --clips 2000          # -> thresholds.json + отчёт FPR
python -m scripts.measure_native_vot              # -> native_vot.json
```

Пока файлов нет, конвейер работает на `thresholds.default` из `manifest.yaml`
и помечает источник порогов как `default` — это видно в ответе API и в отчёте
калибровки. Гейт этапа Ф3 (FPR < 5%) на умолчаниях считать пройденным нельзя.

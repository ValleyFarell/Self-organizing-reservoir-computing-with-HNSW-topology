# Самоорганизующиеся резервуарные вычисления с HNSW-топологией

Этот репозиторий содержит экспериментальный код для учебно-исследовательской работы по резервуарным вычислениям. В проекте реализуется и исследуется модель Liquid HNSW: рекуррентный резервуар с иерархической HNSW-топологией, слой-зависимой динамикой, локальной пластичностью и сравнением с классической эхо-сетью.

Задача проекта состоит не в обучении всех рекуррентных весов напрямую, а в подборе компактного рецепта, по которому строится и самоорганизуется резервуар. Такой подход занимает промежуточное положение между классической эхо-сетью, где внутренняя матрица почти полностью случайна, и полным обучением рекуррентной сети, где требуется дорогое распространение ошибки во времени. В этой реализации оптимизируются параметры топологии, динамики и локального правила пластичности, после чего выходной слой обучается простой линейной гребневой регрессией.

## Идея проекта

В основе проекта лежит гипотеза о том, что вычислительно полезный резервуар должен находиться вблизи критического режима: между слишком упорядоченной динамикой, где сигнал быстро затухает, и хаотической динамикой, где малые различия входа неконтролируемо усиливаются. В такой области сеть одновременно сохраняет память о недавнем входе, порождает богатые нелинейные признаки и остаётся достаточно устойчивой для обучения считывающего слоя.

Модель состоит из четырёх связанных частей.

1. **Генератор топологии.** Вместо однородной случайной матрицы используется граф HNSW. Он даёт иерархическую структуру с короткими путями между узлами, локальными кластерами и узлами-связками. В контексте резервуарных вычислений HNSW используется не для поиска ближайших соседей, а как компактный способ порождать многомасштабную структуру связей.

2. **Слой-зависимая динамика.** Каждый нейрон получает коэффициент утечки, зависящий от HNSW-слоя. Нижние слои реагируют быстрее и лучше отражают локальные изменения входа, а верхние слои работают как более медленные интеграторы контекста. Поэтому геометрическая иерархия HNSW превращается в иерархию временных масштабов.

3. **Жидкое правило Хебба.** После генерации начальных весов резервуар проходит фазу отпечатка данных: входной ряд прогоняется через сеть, а связи меняются по локальному правилу пластичности. Параметры этого правила не являются постоянными. Они модулируются локальным сигналом активности нейрона, который интерпретируется как приближённая оценка близости к критическому режиму. Благодаря этому один и тот же резервуар может усиливать обучение там, где динамика информативна, и включать стабилизирующие члены там, где активность начинает вырождаться или взрываться.

4. **Внешняя оптимизация.** Алгоритм CMA-ES подбирает не отдельные веса, а небольшое число параметров рецепта: размерность скрытого пространства, связность HNSW, геометрию, спектральный радиус, слой-зависимое замедление и параметры пластичности. После этого линейный считывающий слой обучается аналитически, а качество проверяется на временных задачах.

Экспериментальная проверка строится вокруг двух вопросов. Первый: может ли Liquid HNSW давать меньшую ошибку прогноза, чем классическая эхо-сеть при сопоставимом числе нейронов. Второй: появляются ли у хороших конфигураций признаки критической динамики. Для этого сохраняются распределения размеров лавин активности, оценки степенного закона, ковариационные спектры состояний, графики предсказаний и таблицы сравнения с Classical ESN.

Файл `Тема УИРа.txt` содержит расширенное исследовательское описание идеи: мотивацию через резервуарные вычисления, критичность, HNSW-графы, локальную пластичность, эволюционные стратегии и план экспериментальной проверки. README ниже описывает уже реализованную версию кода и команды для воспроизведения экспериментов.

## Структура проекта

```text
UIR/
  config/default_experiment.json  # основной конфиг эксперимента
  main.py                         # запуск одного эксперимента
  run_sweep.py                    # запуск серии экспериментов по сетке
  generate_report.py              # отчёт по CSV, созданному sweep-скриптом
  requirements.txt                # Python-зависимости
  src/
    baseline.py                   # Classical ESN baseline
    diagnostics.py                # лавины активности и спектр ковариации
    dynamics.py                   # динамика Liquid HNSW и пластичность
    optimization.py               # задачи, ridge-readout, CMA-ES
    topology.py                   # HNSW-топология
    visualization.py              # графики эксперимента
```

## Установка

Рекомендуется запускать из папки `UIR`.

```bash
cd UIR
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

Если используется уже существующее окружение из родительской папки проекта:

```bash
..\.venv\Scripts\activate
```

В PowerShell путь без пробела:

```powershell
..\.venv\Scripts\Activate.ps1
```

Если окружение уже активно, достаточно:

```bash
pip install -r requirements.txt
```

## Быстрый запуск

Полный дефолтный эксперимент:

```bash
python main.py
```

Короткая проверка работоспособности на маленькой сети:

```bash
python main.py --neurons 20 --optimizer-neurons 20 --generations 1 --pop-size 2 --train-length 80 --test-length 100 --transient 10 --no-optimizer --output-dir smoke_output --name-prefix smoke
```

Запуск только классического ESN baseline:

```bash
python main.py --baseline-esn true --task narma10
```

Запуск Liquid HNSW на Mackey-Glass:

```bash
python main.py --task mackey_glass --neurons 300 --optimizer-neurons 120 --generations 10 --pop-size 6
```

## Результаты одного запуска

Каждый запуск создаёт папку вида:

```text
experiments_output/run_YYYYMMDD_HHMMSS/
```

Внутри сохраняются:

```text
config_used.json               # фактический конфиг после CLI-переопределений
metrics.json                   # MSE и диагностики критичности
best_config.json               # найденные параметры топологии/пластичности
1_cma_es_convergence.png       # история лучшего loss по поколениям
2_time_series_prediction.png   # сравнение предсказаний Liquid HNSW и ESN
3_avalanche_power_law.png      # распределение лавин активности
4_covariance_spectrum.png      # спектр ковариационной матрицы состояний
```

Для `--baseline-esn true` сохраняются только `config_used.json` и `metrics.json`, потому что Liquid HNSW, CMA-ES и диагностика критичности не запускаются.

### Основные поля `metrics.json`

| Поле | Описание |
|---|---|
| `Task` | Название тестовой задачи. |
| `Test_MSE_Liquid_HNSW` | Финальная ошибка Liquid HNSW после washout-периода. |
| `Test_MSE_Classical_ESN` | Финальная ошибка Classical ESN на той же задаче. |
| `Performance_Improvement_vs_Baseline_Percent` | Процентное улучшение Liquid HNSW относительно ESN; положительное значение означает выигрыш Liquid HNSW. |
| `Criticality.Avalanche_Tau_Exponent` | Оценка экспоненты степенного закона для размеров лавин. |
| `Criticality.Avalanche_KS_Statistic` | KS-статистика согласия с fitted power-law. |
| `Criticality.Avalanche_Count` | Число найденных лавин активности. |
| `Criticality.Mean_Avalanche_Duration` | Средняя длительность лавин. |
| `Criticality.Covariance_Alpha_Decay` | Степень падения спектра ковариационной матрицы состояний. |

### Основные поля `best_config.json`

| Поле | Описание |
|---|---|
| `topology.d` | Размерность латентного пространства, фактически использованная для HNSW. |
| `topology.M` | Связность HNSW. |
| `topology.geometry` | Геометрия латентного пространства. |
| `topology.curvature` | Кривизна гиперболического пространства. |
| `topology.alpha_base` | Базовый leak rate нижнего слоя. |
| `topology.beta` | Коэффициент замедления leak rate по слоям. |
| `topology.rho_target` | Целевой спектральный радиус начальной матрицы. |
| `topology.sigma_init` | Масштаб начальной инициализации весов. |
| `topology.inhibitory_fraction` | Доля тормозных нейронов. |
| `layer_params` | Послойные параметры правила пластичности. Ключи `0..3` соответствуют HNSW-слоям после clipping. |
| `optimizer_final_loss` | Лучшее значение objective CMA-ES. |
| `optimizer_history_loss` | История лучшего loss по поколениям. |

Порядок значений в каждом `layer_params[layer]`: `A`, `B`, `C`, `D`, `eta_0`, `k_eta`, `gamma_0`, `k_gamma`, `alpha_0`, `k_alpha`, `tau_theta`, `tau_ca`, `s_target`.

## Конфигурация эксперимента

Основной файл конфигурации: `config/default_experiment.json`. Любое поле можно поменять в JSON или переопределить аргументом командной строки.

### `experiment`

`output_dir` — корневая папка для результатов. По умолчанию `experiments_output`.

`name_prefix` — префикс папки конкретного запуска. По умолчанию `run`.

`save_plots` — сохранять PNG-графики. Если `false`, эксперимент пишет только JSON-метрики.

### `random_seed`

Глобальный seed для воспроизводимости генерации задач, резервуара и baseline.

### `task`

`name` — временная задача. Доступны:

`narma10` — нелинейная авторегрессионная задача 10-го порядка.

`narma30` — более длинная NARMA-задача 30-го порядка.

`mackey_glass` — прогнозирование хаотического ряда Mackey-Glass.

`train_length` — длина ряда, используемого внутри CMA-ES для оценки кандидатов.

`test_length` — длина финального тестового ряда.

`transient` — сколько начальных шагов отбросить перед обучением readout и расчётом MSE.

### `model`

`neurons` — число нейронов в финальном резервуаре и baseline ESN.

`baseline_esn` — если `true`, запускается только Classical ESN без Liquid HNSW.

### `model.topology`

`dim` — размерность латентного пространства HNSW.

`m_links` — параметр связности HNSW. На нулевом слое используется до `2 * m_links`, на верхних до `m_links`.

`geometry` — метрика латентного пространства: `euclidean` или `hyperbolic`.

`curvature` — кривизна для гиперболической геометрии. Отрицательное значение масштабирует расстояния в Poincare ball.

`alpha_base` — базовый leak rate для нижнего, самого быстрого слоя.

`beta` — коэффициент замедления по HNSW-слоям: `leak_i = alpha_base * beta^(-layer_i)`.

`rho_target` — целевой спектральный радиус начальной рекуррентной матрицы.

`sigma_init` — стандартное отклонение начальных синаптических весов до нормализации.

`inhibitory_fraction` — доля тормозных нейронов. Знак исходящих связей удерживается по закону Дейла.

### `model.plasticity`

`mode` — способ вычисления локального следа активности:

`calcium` — calcium-like интегратор от `abs(x)`, биологически мотивированный дефолт.

`ema` — экспоненциальное среднее квадратов активности.

`bcm_reuse` — переиспользование BCM-порога как следа активности.

`reg_type` — режим ограничения структурных ABCD-коэффициентов: `A`, `B` или `C`. В текущей реализации это влияет на декодирование общего ABCD-блока.

`hierarchy_penalty` — вес штрафа за резкие различия параметров пластичности между соседними HNSW-слоями.

`weight_clip` — ограничение абсолютной величины весов после шага пластичности. Нужен для численной устойчивости.

### `model.baseline`

`spectral_radius` — спектральный радиус Classical ESN.

`sparsity` — вероятность наличия ребра в случайной матрице ESN.

`leak_rate` — единый leak rate Classical ESN.

### `optimizer`

`enabled` — включить CMA-ES. Если `false` или передан `--no-optimizer`, используется нулевой вектор рецепта.

`train_neurons` — число нейронов во внутреннем цикле CMA-ES. Обычно меньше `model.neurons`, чтобы ускорить поиск.

`generations` — число поколений CMA-ES.

`population_size` — число кандидатов в одном поколении.

`sigma` — начальная ширина распределения поиска.

`mu_penalty` — вес штрафа за вырождение эффективного ранга матрицы состояний.

### `readout`

`ridge_alpha` — коэффициент L2-регуляризации линейного ridge-readout.

## Справочник переменных `config/default_experiment.json`

| Переменная | Тип | По умолчанию | Описание |
|---|---:|---:|---|
| `experiment.output_dir` | str | `experiments_output` | Корневая папка, куда сохраняются артефакты одиночных запусков. |
| `experiment.name_prefix` | str | `run` | Префикс имени папки конкретного запуска перед timestamp. |
| `experiment.save_plots` | bool | `true` | Включает сохранение PNG-графиков. |
| `random_seed` | int | `999` | Seed для генерации временных рядов, топологии и baseline ESN. |
| `task.name` | str | `narma10` | Задача: `narma10`, `narma30`, `mackey_glass`. |
| `task.train_length` | int | `1100` | Длина ряда для оценки кандидатов внутри CMA-ES. |
| `task.test_length` | int | `2000` | Длина финального тестового ряда. |
| `task.transient` | int | `200` | Начальные шаги, которые отбрасываются перед обучением readout и расчётом MSE. |
| `model.neurons` | int | `500` | Число нейронов в финальном Liquid HNSW резервуаре и Classical ESN. |
| `model.baseline_esn` | bool | `false` | Если `true`, запускается только Classical ESN без Liquid HNSW. |
| `model.topology.dim` | int | `3` | Размерность латентного пространства HNSW. |
| `model.topology.m_links` | int | `16` | Число ближайших соседей HNSW на верхних слоях; на нулевом слое используется до `2 * m_links`. |
| `model.topology.geometry` | str | `euclidean` | Геометрия расстояний: `euclidean` или `hyperbolic`. |
| `model.topology.curvature` | float | `-1.0` | Кривизна гиперболического пространства; используется при `geometry = hyperbolic`. |
| `model.topology.alpha_base` | float | `0.4` | Leak rate нижнего слоя HNSW. |
| `model.topology.beta` | float | `2.0` | Замедление динамики по слоям: `leak_i = alpha_base * beta^(-layer_i)`. |
| `model.topology.rho_target` | float | `0.95` | Целевой спектральный радиус начальной матрицы `W`. |
| `model.topology.sigma_init` | float | `0.1` | Стандартное отклонение начальных весов до спектральной нормализации. |
| `model.topology.inhibitory_fraction` | float | `0.2` | Доля тормозных нейронов; знаки исходящих весов удерживаются по закону Дейла. |
| `model.plasticity.mode` | str | `calcium` | Локальный след активности: `calcium`, `ema`, `bcm_reuse`. |
| `model.plasticity.reg_type` | str | `C` | Режим ограничения/декодирования ABCD-коэффициентов: `A`, `B`, `C`. |
| `model.plasticity.hierarchy_penalty` | float | `0.01` | Штраф за резкие различия параметров пластичности между соседними слоями. |
| `model.plasticity.weight_clip` | float | `5.0` | Ограничение абсолютного значения весов после шага пластичности. |
| `model.baseline.spectral_radius` | float | `0.95` | Спектральный радиус Classical ESN. |
| `model.baseline.sparsity` | float | `0.1` | Вероятность ненулевой связи в случайной матрице ESN. |
| `model.baseline.leak_rate` | float | `0.4` | Единый leak rate для всех нейронов ESN. |
| `optimizer.enabled` | bool | `true` | Включает внешний цикл CMA-ES. |
| `optimizer.train_neurons` | int | `200` | Размер резервуара во внутреннем цикле CMA-ES; обычно меньше финального `model.neurons`. |
| `optimizer.generations` | int | `30` | Число поколений CMA-ES. |
| `optimizer.population_size` | int | `6` | Число кандидатов в каждом поколении. |
| `optimizer.sigma` | float | `0.5` | Начальная ширина распределения поиска CMA-ES. |
| `optimizer.mu_penalty` | float | `0.1` | Вес штрафа за вырождение эффективного ранга матрицы состояний. |
| `readout.ridge_alpha` | float | `0.001` | L2-регуляризация линейного ridge-readout. |

## CLI-переопределения

Примеры:

```bash
python main.py --config config/default_experiment.json --task narma30 --neurons 400 --generations 20
```

```bash
python main.py --geometry hyperbolic --curvature -1.2 --m-links 20 --beta 1.8
```

```bash
python main.py --plasticity-mode ema --hierarchy-penalty 0.05 --weight-clip 3.0
```

Поддерживаемые аргументы:

```text
--config
--seed
--output-dir
--name-prefix
--task
--train-length
--test-length
--transient
--neurons / -n
--baseline-esn
--dim / -d
--m-links / -m
--geometry
--curvature
--alpha-base
--beta
--rho-target
--sigma-init
--plasticity-mode
--reg-type
--hierarchy-penalty
--weight-clip
--optimizer-neurons
--generations / -g
--pop-size / -p
--sigma
--mu-penalty
--no-optimizer
--ridge-alpha
```

## Массовые эксперименты

`run_sweep.py` запускает серию экспериментов по сетке `SWEEP_GRID` и сохраняет CSV:

```bash
python run_sweep.py
```

Перед долгим запуском стоит проверить декартово произведение сетки:

```bash
python run_sweep.py --dry-run
```

Быстрый реальный smoke-sweep:

```bash
python run_sweep.py --limit 3 --generations 1 --pop-size 2 --optimizer-neurons 16 --train-length 70 --test-length 90 --transient 10 --report-file smoke_sweep.csv --output-dir smoke_output
```

Полноценный sweep по текущей сетке `SWEEP_GRID`, результаты которого удобно изучать отчётом:

```bash
python run_sweep.py --generations 15 --pop-size 8 --optimizer-neurons 200 --train-length 1100 --test-length 2000 --transient 200 --report-file global_sweep_report_full.csv --output-dir experiments_output
python generate_report.py --csv global_sweep_report_full.csv --output-dir analysis_report_full --top-k 10
```

Если нужно больше исследовательских точек, расширьте списки `SWEEP_GRID` в начале `run_sweep.py`, например добавьте `neurons: [200, 300, 500]`, `m_links: [12, 16, 20]`, `plasticity_mode: ["calcium", "ema"]`. После изменения сетки сначала запустите `python run_sweep.py --dry-run`, чтобы увидеть точное число прогонов и команды.

Полезные флаги `run_sweep.py`:

```text
--config           JSON-конфиг, передаваемый в main.py
--output-dir       папка для артефактов отдельных запусков
--report-file      путь к CSV-отчёту
--skip-baseline    не запускать baseline-only строки
--skip-liquid      не запускать Liquid HNSW строки
--dry-run          только напечатать команды и CSV со статусом dry_run
--limit            ограничить число запусков
--generations      переопределить число поколений CMA-ES
--pop-size         переопределить размер популяции
--optimizer-neurons
--train-length
--test-length
--transient
```

CSV содержит статус запуска, тип модели, задачу, параметры сетки, MSE Liquid HNSW и Classical ESN, процент улучшения, диагностики критичности, финальный loss CMA-ES, время выполнения и путь к артефактам. Каждый запуск получает уникальный `name_prefix`, поэтому `run_sweep.py` не зависит от поиска «самой свежей» папки.

### Переменные `run_sweep.py`

| Переменная | Где задаётся | Описание |
|---|---|---|
| `SWEEP_GRID["neurons"]` | код `run_sweep.py` | Список размеров финального резервуара для сравнения. |
| `SWEEP_GRID["task"]` | код `run_sweep.py` | Список задач: `narma10`, `narma30`, `mackey_glass`. |
| `SWEEP_GRID["geometry"]` | код `run_sweep.py` | Геометрии Liquid HNSW: `euclidean`, `hyperbolic`. |
| `SWEEP_GRID["m_links"]` | код `run_sweep.py` | Значения связности HNSW. |
| `SWEEP_GRID["beta"]` | код `run_sweep.py` | Значения слой-зависимого замедления динамики. |
| `SWEEP_GRID["plasticity_mode"]` | код `run_sweep.py` | Режимы локального следа активности: `calcium`, `ema`, `bcm_reuse`. |
| `SWEEP_GRID["reg_type"]` | код `run_sweep.py` | Режимы ограничения ABCD-блока: `A`, `B`, `C`. |
| `BASELINE_GRID_KEYS` | код `run_sweep.py` | Поля, по которым создаются отдельные baseline-only запуски. Сейчас это `neurons` и `task`. |
| `DEFAULT_RUN_OPTIONS["optimizer_neurons"]` | код/CLI | Размер резервуара во внутреннем CMA-ES цикле. |
| `DEFAULT_RUN_OPTIONS["generations"]` | код/CLI | Число поколений CMA-ES для Liquid HNSW строк. |
| `DEFAULT_RUN_OPTIONS["population_size"]` | код/CLI | Размер популяции CMA-ES. |
| `DEFAULT_RUN_OPTIONS["train_length"]` | код/CLI | Длина тренировочного ряда для CMA-ES. |
| `DEFAULT_RUN_OPTIONS["test_length"]` | код/CLI | Длина финального тестового ряда. |
| `DEFAULT_RUN_OPTIONS["transient"]` | код/CLI | Число отбрасываемых начальных шагов. |

### Колонки sweep CSV

| Колонка | Описание |
|---|---|
| `Run_Index` | Порядковый номер запуска внутри sweep. |
| `Status` | `ok`, `failed`, `missing_metrics`, `missing_artifacts` или `dry_run`. |
| `Model_Type` | `Classical_ESN` или `Liquid_HNSW`. |
| `Task` | Название временной задачи. |
| `Neurons` | Размер финального резервуара. |
| `Geometry` | Геометрия Liquid HNSW или `N/A` для baseline-only строк. |
| `M_Links` | HNSW-связность или `N/A` для baseline-only строк. |
| `Beta` | Слой-зависимое замедление или `N/A` для baseline-only строк. |
| `Plasticity_Mode` | Режим следа активности или `N/A` для baseline-only строк. |
| `Reg_Type` | Режим ABCD-регуляризации или `N/A` для baseline-only строк. |
| `Optimizer_Neurons` | Размер резервуара внутри CMA-ES или `N/A` для baseline-only строк. |
| `Generations` | Число поколений CMA-ES или `N/A` для baseline-only строк. |
| `Population_Size` | Размер популяции CMA-ES или `N/A` для baseline-only строк. |
| `Train_Length` | Длина ряда в оптимизации. |
| `Test_Length` | Длина финального тестового ряда. |
| `Transient` | Длина washout-периода. |
| `MSE_Liquid_HNSW` | Финальный MSE Liquid HNSW; пусто для baseline-only строк. |
| `MSE_Classical_ESN` | Финальный MSE Classical ESN. В Liquid строках это ESN, запущенный тем же `main.py` на той же задаче. |
| `Improvement_Percent` | `(MSE_ESN - MSE_Liquid) / MSE_ESN * 100`. Положительное значение означает выигрыш Liquid HNSW. |
| `Avalanche_Tau` | Оценка экспоненты распределения лавин активности Liquid HNSW. |
| `Avalanche_KS` | KS-статистика для степенного закона лавин. |
| `Avalanche_Count` | Число найденных лавин. |
| `Covariance_Alpha` | Оценка степени падения спектра ковариационной матрицы состояний. |
| `Optimizer_Final_Loss` | Лучший loss CMA-ES из `best_config.json`. |
| `Execution_Time_Sec` | Время выполнения запуска в секундах. |
| `Artifacts_Dir` | Папка с `metrics.json`, `config_used.json`, графиками и `best_config.json`. |
| `Error` | Текст ошибки, если запуск не завершился штатно. |

После завершения sweep можно собрать markdown-отчёт и графики:

```bash
python generate_report.py
```

Для конкретного CSV:

```bash
python generate_report.py --csv smoke_sweep.csv --output-dir smoke_analysis_report --top-k 3
```

Полезные флаги `generate_report.py`:

```text
--csv          путь к CSV; если не указан, берётся последний global_sweep_report_*.csv
--output-dir   папка для markdown-отчёта и графиков
--top-k        сколько лучших Liquid HNSW конфигураций показать
```

Скрипт создаёт `summary_report.md`, `mse_comparison.png`, `improvement_distribution.png` и, если есть Liquid HNSW-результаты с лавинной диагностикой, `criticality_scatter.png`.

`generate_report.py` также создаёт `paired_model_comparison.csv`. Это отдельная таблица парного сравнения каждого Liquid HNSW запуска с Classical ESN:

| Колонка | Описание |
|---|---|
| `Task` | Задача. |
| `Neurons` | Размер резервуара. |
| `Geometry`, `M_Links`, `Beta`, `Plasticity_Mode`, `Reg_Type` | Параметры Liquid HNSW запуска. |
| `Liquid_MSE` | MSE Liquid HNSW. |
| `ESN_MSE` | MSE Classical ESN для той же задачи и размера. |
| `Delta_MSE_ESN_minus_Liquid` | Разница `ESN_MSE - Liquid_MSE`; положительное значение означает выигрыш Liquid HNSW. |
| `Improvement_Percent` | Процентное улучшение относительно ESN. |
| `Baseline_Source` | `embedded`, если ESN был посчитан внутри Liquid запуска; `baseline_row`, если взят отдельный baseline-only запуск из CSV. |
| `Liquid_Artifacts_Dir` | Папка артефактов Liquid HNSW запуска. |

Да, сравнение с Classical ESN есть. Для одиночного запуска Liquid HNSW оно сохраняется в `metrics.json` и на графике `2_time_series_prediction.png`. Для sweep сравнение доступно в колонках `MSE_Liquid_HNSW`, `MSE_Classical_ESN`, `Improvement_Percent`, в графиках `mse_comparison.png` и `improvement_distribution.png`, а также в `paired_model_comparison.csv`.


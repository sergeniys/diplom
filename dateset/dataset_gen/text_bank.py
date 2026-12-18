"""Mixed Russian/English + mathematical text bank and deterministic LaTeX escaping."""

from __future__ import annotations

import random
import textwrap
from typing import Dict, List, Tuple

from .config import HOMOGLYPH_PAIRS

# Raw Unicode texts (NO LaTeX escaping here!).
# Explicitly includes real identifiers and LaTeX special chars: _, %, &, #, $, <=, !=, :=, arr[i].
TEXT_DOMAINS: Dict[str, Dict[str, List[str]]] = {
    "math": {
        "inputs": [
            "Ввод a, b, c",
            "Ввод eps, max_iter",
            "Ввод границ [x_min, x_max]",
            "Ввод матрицы A[n][n]",
            "Ввод x_0, step_h",
            "Чтение вектора X[1..n]",
        ],
        "outputs": [
            "Вывод корней x_1, x_2",
            "Вывод суммы sum_val",
            "Вывод погрешности delta",
            "Печать таблицы корней",
            "Вывод результата res",
        ],
        "inits": [
            "sum_val := 0; iter := 0",
            "D := b*b - 4*a*c",
            "h := (b - a) / n",
            "eps := 0.001; k := 1",
            "norm_x := 0; flag := 0",
        ],
        "processes": [
            "x_next := x - f(x) / df(x)",
            "sum_val := sum_val + y * h",
            "diff := |x_next - x|",
            "iter := iter + 1",
            "rem := val % 10",
            "mask := a & b",
            "det_val := det_val * A[k]",
            "err_pct := err * 100%",
        ],
        "conditions": [
            "D >= 0",
            "diff < eps",
            "iter < max_iter",
            "x % 2 == 0",
            "i <= n",
            "a & b != 0",
            "val != 0",
        ],
        "subroutines": [
            "Вычисление f(x, y)",
            "Поиск производной df(x)",
            "Метод Гаусса(A, B)",
            "Инверсия матрицы(A, n)",
            "CalcNorm(vec_x, n)",
        ],
        "for_headers": [
            "i := 1, n, 1",
            "k := 0, m - 1, 1",
            "iter := 1, max_iter, 1",
            "j := 1, n, 2",
        ],
        "prep_inits": [
            "Настройка шага h := 0.01",
            "Иниц. счетчика iter := 0",
            "Установка точности 0.1%",
        ],
    },
    "arrays": {
        "inputs": [
            "Ввод размера n",
            "Ввод массива arr[0..n-1]",
            "Ввод ключа key_val",
            "Ввод лимита max_cnt",
            "Чтение списка items",
        ],
        "outputs": [
            "Вывод массива arr",
            "Вывод индекса found_idx",
            "Вывод max_val, min_val",
            "Вывод счетчика cnt",
            "Печать отчета #1",
        ],
        "inits": [
            "max_val := arr[0]; idx := 0",
            "left := 0; right := n - 1",
            "cnt := 0; sum_arr := 0",
            "swapped := 0; i := 0",
        ],
        "processes": [
            "tmp := arr[i]; arr[i] := arr[j]",
            "max_val := arr[i]",
            "cnt := cnt + 1",
            "sum_arr := sum_arr + arr[i]",
            "mid := (left + right) / 2",
            "left := mid + 1",
            "right := mid - 1",
            "arr[i] := arr[i] % mod_k",
            "flags := flags & mask_bit",
        ],
        "conditions": [
            "arr[i] > max_val",
            "arr[mid] == key_val",
            "left <= right",
            "arr[i] % 2 == 0",
            "swapped != 0",
            "cnt < max_cnt",
            "i < n",
        ],
        "subroutines": [
            "QuickSort(arr, 0, n-1)",
            "BinarySearch(arr, key_val)",
            "SwapItems(arr, i, j)",
            "PrintArray(arr, n)",
            "Слияние массивов(A, B)",
        ],
        "for_headers": [
            "i := 0, n - 1, 1",
            "j := i + 1, n - 1, 1",
            "p := 1, n, 1",
            "idx := 0, len_a - 1, 1",
        ],
        "prep_inits": [
            "Подготовка буфера buf_n",
            "Сброс индексов i, j := 0",
            "Установка границ [0..n]",
        ],
    },
    "embedded": {
        "inputs": [
            "Опрос датчика temp_c",
            "Чтение АЦП ch_0..ch_3",
            "Прием пакета UART",
            "Чтение регистра STATUS",
            "Запрос CAN ID #120",
        ],
        "outputs": [
            "Установка ШИМ pwm_out",
            "Включение реле защиты",
            "Передача телеметрии",
            "Сигнал тревоги ALARM",
            "Запись лога #err",
        ],
        "inits": [
            "pwm_out := 0; state := 0",
            "err_cnt := 0; tout := 100",
            "adc_val := 0; crc_ok := 1",
        ],
        "processes": [
            "pwm := kp * err + kd * derr",
            "val := (val & 0xFF) % 100",
            "crc := UpdateCRC(crc, b)",
            "err_cnt := err_cnt + 1",
            "load_pct := pwm * 100%",
            "watchdog := 0",
        ],
        "conditions": [
            "temp_c > TEMP_MAX",
            "crc == pkt_crc",
            "err_cnt <= 5",
            "status & 0x01 != 0",
            "btn_press == 1",
            "tout > 0",
        ],
        "subroutines": [
            "Калибровка(sensor_id)",
            "Фильтр Калмана(z, x_est)",
            "SendUART(buf, pkt_len)",
            "Сброс таймера WDT()",
        ],
        "for_headers": [
            "ch := 0, 3, 1",
            "tick := 1, 100, 1",
            "retry := 1, 3, 1",
        ],
        "prep_inits": [
            "Настройка АЦП (12 бит)",
            "Иниц. порта UART #1",
            "Сброс флагов прерываний",
        ],
    },
    "network": {
        "inputs": [
            "Чтение запроса req_id",
            "Прием TLS-сессии",
            "Чтение JWT токена",
            "Загрузка user_id",
        ],
        "outputs": [
            "Ответ HTTP 200 OK",
            "Ответ HTTP 403",
            "Отправка JSON ответа",
            "Запись в access_log",
        ],
        "inits": [
            "cache_hit := 0; retry := 0",
            "status := 200; auth_ok := 0",
            "rate_rem := max_req",
        ],
        "processes": [
            "user := DB.Find(uid)",
            "claims := VerifyJWT(tok)",
            "rate_rem := rate_rem - 1",
            "hash_k := id % shard_cnt",
            "perm := role & ACCESS_BIT",
            "fee := price * 5% + $2",
        ],
        "conditions": [
            "tok != null",
            "exp_ts > now_ts",
            "is_active == 1",
            "cache_hit == 1",
            "rate_rem > 0",
            "role & ADMIN != 0",
        ],
        "subroutines": [
            "Проверка прав(user, res)",
            "Генерация токена(uid)",
            "Шифрование AES(data, key)",
            "Обновление кэша(key_id)",
        ],
        "for_headers": [
            "req_i := 1, batch_sz, 1",
            "att := 1, MAX_TRY, 1",
            "shard := 0, k - 1, 1",
        ],
        "prep_inits": [
            "Иниц. пула соединений",
            "Загрузка конфига #net",
            "Настройка таймаута 500мс",
        ],
    },
    "business": {
        "inputs": [
            "Ввод заказа order_id",
            "Чтение прайса ($USD)",
            "Ввод скидки disc_pct%",
            "Чтение клиента #cust_id",
        ],
        "outputs": [
            "Печать чека (итог $sum)",
            "Вывод отчета #report_id",
            "Отправка счета клиенту",
            "Вывод налога tax_val",
        ],
        "inits": [
            "total := $0; disc := 0%",
            "tax_rate := 20%; ok := 1",
            "order_cnt := 0",
        ],
        "processes": [
            "total := price * qty",
            "disc := total * 10%",
            "net_sum := total - disc",
            "tag := #VIP & #PAID",
            "bonus := pts % 100",
            "fee := $5 + total * 2%",
        ],
        "conditions": [
            "total >= $100",
            "is_vip & has_card",
            "disc <= 25%",
            "qty != 0",
            "paid_flag == 1",
        ],
        "subroutines": [
            "Расчет НДС(net_sum, 20%)",
            "Проверка баланса(acct_id)",
            "Проводка платежа(#tx_id)",
            "Экспорт CSV(items_list)",
        ],
        "for_headers": [
            "item_i := 1, item_cnt, 1",
            "m := 1, 12, 1",
        ],
        "prep_inits": [
            "Иниц. кассы #1 ($RUB)",
            "Загрузка ставок НДС 20%",
            "Сброс итогов дня",
        ],
    },
    "english": {
        "inputs": [
            "Read N",
            "Input A, B, X",
            "Get user data",
            "Read array items",
            "Load config file",
            "Read count K",
        ],
        "outputs": [
            "Print result",
            "Output sum",
            "Print error",
            "Show status OK",
            "Write log entry",
            "Display answer",
        ],
        "inits": [
            "M = 1; F = 1",
            "sum = 0; i = 1",
            "count = 0",
            "x = 0; flag = 0",
            "idx = 0; max = 0",
        ],
        "processes": [
            "F = F * M",
            "M = M + 1",
            "Process 1",
            "Process 2",
            "Update state",
            "sum = sum + val",
            "Compute delta",
            "Step next",
        ],
        "conditions": [
            "M == N?",
            "x > 0?",
            "i <= n",
            "Choice",
            "Is valid?",
            "a < b?",
            "count != 0",
        ],
        "subroutines": [
            "SortList(arr)",
            "Validate(data)",
            "ParseInput(raw)",
            "SendReport(id)",
        ],
        "for_headers": [
            "i = 1, N, 1",
            "k = 0, len - 1, 1",
        ],
        "prep_inits": [
            "Init buffer",
            "Reset counters",
            "Setup timer",
        ],
    },
    "school_simple": {
        "inputs": [
            "ввод: A, B, X",
            "Читаем два числа",
            "Получить данные",
            "Ввести N",
            "Ввод числа x",
            "Прочитать текст",
        ],
        "outputs": [
            "Печатаем сумму",
            "Вывод S",
            "Вывести ответ",
            "Показать итог",
            "Вывод результата",
            "Печать числа",
        ],
        "inits": [
            "S := 0",
            "a := 1",
            "i := 1; k := 0",
            "Шаг 0",
            "sum := 0",
        ],
        "processes": [
            "Складываем их",
            "Процесс 1",
            "Процесс 2",
            "Процесс 3",
            "S := S + a",
            "a := a + 1",
            "Выполнить действие",
            "Обновить значение",
            "Шаг алгоритма",
            "Сделать проверку",
        ],
        "conditions": [
            "Выбор",
            "a <= 10",
            "x > 0",
            "A <= X и X <= B",
            "Число четное?",
            "Готово?",
            "i < N",
        ],
        "subroutines": [
            "Расчет(A, B)",
            "Печать отчета()",
            "Проверка()",
            "Обработка(x)",
        ],
        "for_headers": [
            "i := 1, 10, 1",
            "k := 1, N, 1",
        ],
        "prep_inits": [
            "Подготовка данных",
            "Настройка параметров",
            "Обнулить счетчик",
        ],
    },
}

START_TEXTS: Tuple[str, ...] = ("Начало", "начало", "НАЧАЛО", "Пуск", "Старт", "Вход", "Start")
END_TEXTS: Tuple[str, ...] = ("Конец", "конец", "КОНЕЦ", "Останов", "Стоп", "Выход", "End")

# GOST п. 3.2.2.6 Loop Boundary pairs: (loop_start_text, loop_end_text)
LOOP_BOUNDARY_PAIRS: Tuple[Tuple[str, str], ...] = (
    ("Цикл i := 1..n", "Цикл i"),
    ("Цикл k := 0..m-1", "Цикл k"),
    ("Цикл A: idx < len", "Цикл A"),
    ("Цикл B: err > eps", "Цикл B"),
    ("Цикл j := 1, n, 2", "Конец j"),
    ("Цикл C: step <= N", "Цикл C"),
    ("Цикл row := 0..H-1", "Цикл row"),
    ("Цикл retry := 1..3", "Конец retry"),
    ("Цикл p := 1..cnt", "Цикл p"),
)

# GOST п. 3.4.3 / п. 4.1.4 Algorithm comments
COMMENT_TEXTS: Tuple[str, ...] = (
    "Точность eps = 1e-6",
    "См. табл. 2.1",
    "Проверка границ [0..n-1]",
    "Инвариант: sum >= 0",
    "Сложность O(n log n)",
    "Повтор при сбое CRC",
    "Таймаут 500 мс",
    "Буфер размера 4 КБ",
    "Округление до 0.01%",
    "Защита от деления на 0",
    "Кодировка UTF-8",
    "Ввод с контролем типа",
    "См. модуль utils.py",
    "Параллельный пул потоков",
)

# GOST п. 4.3.1.1-4.3.1.2 Multi-way switch / 3-way comparison headers & labels
SWITCH_3WAY_CASES: Tuple[Tuple[str, Tuple[str, str, str]], ...] = (
    ("Сравнить A, B", ("A < B", "A = B", "A > B")),
    ("Знак числа x", ("x < 0", "x = 0", "x > 0")),
    ("Код ответа code", ("200", "404", "500")),
    ("Режим mode_id", ("1", "2", "3")),
    ("Сравнить key, mid", ("<", "=", ">")),
    ("Статус узла st", ("0", "1", "2")),
)

# LaTeX special character escape table for T2A text mode
_LATEX_ESCAPES: Dict[str, str] = {
    "\\": r"\textbackslash{}",
    "{": r"\{",
    "}": r"\}",
    "_": r"\_",
    "%": r"\%",
    "&": r"\&",
    "#": r"\#",
    "$": r"\$",
    "^": r"\textasciicircum{}",
    "~": r"\textasciitilde{}",
    "<": r"\textless{}",
    ">": r"\textgreater{}",
}


def escape_latex(text: str) -> str:
    """Deterministically escapes all LaTeX special characters for safe T2A text rendering."""
    return "".join(_LATEX_ESCAPES.get(ch, ch) for ch in text)


def format_node_tex(raw_text: str, gost_type: str) -> str:
    """
    Wraps long raw text onto 1-2 short lines for TikZ node rendering and deterministically
    escapes all LaTeX special characters. Raw text in graph.json remains untouched.
    """
    if gost_type == "parallel":
        return ""
    if gost_type == "ellipsis":
        return r"\dots"
    if gost_type == "connector":
        return escape_latex(raw_text.strip())

    # Tight wrap limits so text NEVER overflows angled shapes (diamond/trapezium/signal)
    max_width_map = {
        "decision": 13,
        "data": 13,
        "preparation": 15,
        "terminator": 14,
        "predefined_process": 16,
        "process": 19,
        "loop_start": 17,
        "loop_end": 17,
        "comment": 18,
    }
    max_w = max_width_map.get(gost_type, 18)

    lines: List[str] = []
    for paragraph in raw_text.split("\n"):
        paragraph = paragraph.strip()
        if not paragraph:
            continue
        if len(paragraph) <= max_w:
            lines.append(paragraph)
        else:
            wrapped = textwrap.wrap(paragraph, width=max_w, break_long_words=False, break_on_hyphens=False)
            # Keep at most 2 lines for clean GOST block proportions
            if len(wrapped) > 2:
                wrapped = [wrapped[0], " ".join(wrapped[1:])]
            lines.extend(wrapped)

    # Use \\{} so a leading '[' on the next line (e.g. [0..n]) is never parsed as \\'s optional spacing arg!
    return r"\\{}".join(escape_latex(ln) for ln in lines) if lines else ""


def sample_connector_pair_ids(
    rng: random.Random,
    used_canon: set,
    force_homoglyph: bool = False,
    cross_script_mismatch: bool = False,
) -> Tuple[str, str]:
    """
    Returns (ext_label, int_label) for a paired external/internal connector.
    Supports digits, Cyrillic/Latin letters, and explicit homoglyph pairs (А/A, В/B, Р/P, ...).
    """
    for _ in range(100):
        use_homoglyph = force_homoglyph or (rng.random() < 0.55)
        if use_homoglyph:
            cyr, lat = rng.choice(HOMOGLYPH_PAIRS)
            suffix = "" if rng.random() < 0.65 else str(rng.randint(1, 9))
            canon = f"{lat}{suffix}"
            if canon in used_canon:
                continue
            used_canon.add(canon)
            if cross_script_mismatch or rng.random() < 0.45:
                # One connector uses Cyrillic, its pair uses the visually identical Latin homoglyph!
                if rng.random() < 0.5:
                    return f"{cyr}{suffix}", f"{lat}{suffix}"
                return f"{lat}{suffix}", f"{cyr}{suffix}"
            else:
                ch = cyr if rng.random() < 0.65 else lat
                return f"{ch}{suffix}", f"{ch}{suffix}"
        else:
            if rng.random() < 0.70:
                num = str(rng.randint(1, 19))
                if num in used_canon:
                    continue
                used_canon.add(num)
                return num, num
            else:
                letter = rng.choice(["Б", "Г", "Д", "Ж", "И", "Л", "П", "Ф", "Э", "D", "F", "G", "L", "N", "S"])
                if letter in used_canon:
                    continue
                used_canon.add(letter)
                return letter, letter

    # Fallback guaranteed unique
    idx = len(used_canon) + 1
    s = str(idx)
    used_canon.add(s)
    return s, s

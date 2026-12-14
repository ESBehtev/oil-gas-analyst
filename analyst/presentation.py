"""Пояснение к численному прогнозу для всех интерфейсов."""

from .forecast import ELASTICITY_SOURCE, SUPPLY_SOURCE


def forecast_message(prediction, historical):
    if historical:
        message = f"Исторический расчёт Brent по данным ряда до {prediction['as_of']}."
    else:
        message = f"Расчёт среднемесячной цены Brent по данным ряда до {prediction['as_of'][:7]}."
    if prediction["points"]:
        message += f" Первый прогнозный месяц — {prediction['points'][0]['month'][:7]}."
        if len(prediction["points"]) > 1:
            message += f" Последний месяц расчёта — {prediction['points'][-1]['month'][:7]}."
    message += (
        " Точную будущую цену определить нельзя. Диапазон рассчитан по историческим ошибкам "
        "модели и отражает неопределённость, а не гарантированные границы цены."
    )
    if prediction.get("scenario"):
        scenario = prediction["scenario"]
        rows = [
            f"{point['month'][:7]}: {point['low']:.2f}–{point['high']:.2f} USD/барр"
            for point in scenario["points"]
        ]
        message += (
            "\n\nУсловный сценарий: "
            + "; ".join(rows)
            + f". Сокращение {scenario['reduction_mbd']} млн барр./сутки относительно "
            f"базовой добычи {scenario['baseline_mbd']} млн барр./сутки "
            f"за {scenario['baseline_month']}; суммарная эластичность "
            f"{scenario['elasticity_range'][0]}–{scenario['elasticity_range'][1]}. "
            + (
                "База: EIA STEO, мировая добыча сырой нефти; значения эластичности 0,20 и 0,26 — "
                "две иллюстративные калибровки по исследованию ФРС, не границы доверительного интервала. "
                f"Источники: {SUPPLY_SOURCE} ; {ELASTICITY_SOURCE}. "
                if scenario.get("automatic")
                else "Допущения заданы пользователем. "
            )
            + "Сокращение мировой добычи считается "
            "чистым шоком и постоянным на всём горизонте; "
            "диапазон отражает только чувствительность к эластичности, не вероятность "
            "и не проверенный причинный прогноз. Запасы и другие шоки не учтены."
        )
    return message

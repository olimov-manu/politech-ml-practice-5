        ls=["-", "-", "--", ":"][len(metrics) - 1],
    )

    # Свободный член обозначаем номером -1. Остальные коэффициенты
    # связываем с интервалами в порядке столбцов обученной модели.
    coeff.append([name, "intercept", -1, m.intercept_[0]])
    for f in h:
        interval_ids = s[(s.field == f) & (s.ref == 0)].bin
        for j, k in zip(interval_ids, blocks[f]):
            coeff.append([name, f, j, m.coef_[0][c.index(k)]])

# Диагональ соответствует случайному ранжированию.
ax.plot([0, 1], [0, 1], color="gray", ls="--")
ax.set(
    xlabel="Доля ложноположительных решений",
    ylabel="Доля выявленных возвратов",
)
ax.legend()
fig.tight_layout()
fig.savefig("roc.png", dpi=190)


# 6. Сохранение метрик, коэффициентов и прогнозов
pd.DataFrame(
    metrics, columns=["model", "train_auc", "test_auc", "delta"]
).to_csv("metrics.csv", index=False)
print(metrics)

co = pd.DataFrame(coeff, columns=["model", "field", "bin", "beta"])
# Для индикатора exp(beta) — отношение шансов к базовому интервалу
# при прочих равных. Для свободного члена это базовые шансы.
co["OR"] = np.exp(co.beta)
co.to_csv("coefficients.csv", index=False)
print(co[(co.model == "Stepwise") & co.field.isin(["R", "F", "ActiveWeeks"])])

# Первыми выводим наблюдения с наибольшей вероятностью возврата по Stepwise.
out.sort_values("Stepwise", ascending=False).to_csv(
    "scores.csv", sep=";", decimal=",", float_format="%.9f"
)

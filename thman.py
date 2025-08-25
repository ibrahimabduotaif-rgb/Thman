"""
Python script for analyzing and visualizing Twitter data.

This script expects a CSV file exported from TWExportly containing tweets
by Thmanyah. It includes several functions for computing and summarizing
various metrics such as top tweets by interaction, the best hour for
views, annual trends, save-rate statistics, and more. Additionally, it
provides simple prediction functions to estimate whether views will
increase next week and what the total views for the next year might
look like using basic machine learning models.

Usage:
    python thman.py

The script will read the data from the specified CSV path, compute
statistics, print them to the console, and run prediction models.
"""

import pandas as pd
from pathlib import Path

# === 1) إعداد المسارات ===
DATA_NAME = "TwExportly_thmanyah_tweets_2025_08_25.csv"
DATA_PATH = Path(r"C:\Users\hp\OneDrive\سطح المكتب\Project8") / DATA_NAME

# الأعمدة المطلوبة بالضبط حسب رأس الملف
COL_TEXT = "text"
COL_FAV = "favorite_count"
COL_RT = "retweet_count"
COL_REP = "reply_count"
COL_VIEW = "view_count"
COL_DT = "created_at"
COL_TAGS = "hashtags"
COL_BM = "bookmark_count"

USECOLS = [COL_TEXT, COL_FAV, COL_RT, COL_REP, COL_VIEW, COL_DT, COL_TAGS, COL_BM]


def load_df(path: Path) -> pd.DataFrame:
    """Load and preprocess the tweet data.

    This function reads the CSV file with the columns specified in
    USECOLS, converts relevant columns to numeric types, parses the
    created_at column as datetimes, and drops any rows missing
    these essential values.

    Args:
        path: Full path to the CSV file.

    Returns:
        A processed pandas DataFrame ready for analysis.
    """
    df = pd.read_csv(
        path,
        usecols=USECOLS,
        dtype={COL_TEXT: "string", COL_TAGS: "string"},
        encoding="utf-8",
        low_memory=False,
    )
    for c in [COL_FAV, COL_RT, COL_REP, COL_VIEW, COL_BM]:
        df[c] = pd.to_numeric(df[c], errors="coerce").fillna(0).astype("Int64")
    df[COL_DT] = pd.to_datetime(df[COL_DT], errors="coerce")
    df = df.dropna(subset=[COL_DT, COL_VIEW])
    return df


def top10_by_interaction(df: pd.DataFrame) -> pd.DataFrame:
    """Return the top 10 tweets by interaction.

    Interaction is calculated as the sum of retweets, views, replies, and
    favorites. A separate column including bookmarks is also provided.

    Args:
        df: The tweets DataFrame.

    Returns:
        A DataFrame with the top 10 tweets sorted by interaction_sum.
    """
    df = df.copy()
    df["interaction_sum"] = (
        df[COL_RT].astype(int)
        + df[COL_VIEW].astype(int)
        + df[COL_REP].astype(int)
        + df[COL_FAV].astype(int)
    )
    df["interaction_sum_plus_bookmark"] = df["interaction_sum"] + df[COL_BM].astype(int)
    cols = [
        COL_TEXT,
        COL_RT,
        COL_VIEW,
        COL_REP,
        COL_FAV,
        COL_BM,
        "interaction_sum",
        "interaction_sum_plus_bookmark",
    ]
    return (
        df.sort_values("interaction_sum", ascending=False)[cols]
        .head(10)
        .reset_index(drop=True)
    )


def best_view_hour(df: pd.DataFrame):
    """Calculate the hour of the day with the most views.

    Args:
        df: The tweets DataFrame.

    Returns:
        A tuple containing the best hour, total views at that hour, and
        the full hourly breakdown.
    """
    temp = df.copy()
    temp["hour"] = temp[COL_DT].dt.hour
    views_by_hour = (
        temp.groupby("hour", as_index=False)[COL_VIEW]
        .sum()
        .sort_values(COL_VIEW, ascending=False)
    )
    best_row = views_by_hour.iloc[0]
    return int(best_row["hour"]), int(best_row[COL_VIEW]), views_by_hour


def year_views_trend(df: pd.DataFrame):
    """Compute yearly view totals and their differences.

    Args:
        df: The tweets DataFrame.

    Returns:
        A tuple containing the views by year DataFrame and a list of
        dictionaries describing the change from one year to the next.
    """
    temp = df.copy()
    temp["year"] = temp[COL_DT].dt.year
    wanted_years = [2023, 2024, 2025]
    views_by_year = (
        temp[temp["year"].isin(wanted_years)]
        .groupby("year", as_index=False)[COL_VIEW]
        .sum()
        .sort_values("year")
        .reset_index(drop=True)
    )
    trend = []
    for i in range(1, len(views_by_year)):
        prev_y, prev_v = int(views_by_year.loc[i - 1, "year"]), int(
            views_by_year.loc[i - 1, COL_VIEW]
        )
        cur_y, cur_v = int(views_by_year.loc[i, "year"]), int(
            views_by_year.loc[i, COL_VIEW]
        )
        diff = cur_v - prev_v
        label = "زيادة" if diff > 0 else ("انخفاض" if diff < 0 else "ثابت")
        trend.append({"from": prev_y, "to": cur_y, "diff": diff, "label": label})
    return views_by_year, trend


def _load_with_extra(extra_cols):
    """Load the file with additional columns on demand.

    This helper function is used by other analytical functions that
    require columns beyond the default USECOLS. It ensures we do
    not mutate the original DataFrame when adding new data.

    Args:
        extra_cols: List of additional column names to read from disk.

    Returns:
        A DataFrame with both the base and extra columns.
    """
    usecols = list(dict.fromkeys(USECOLS + extra_cols))
    df2 = pd.read_csv(
        DATA_PATH,
        usecols=usecols,
        dtype={"text": "string", "hashtags": "string", "urls": "string", "media_type": "string"},
        encoding="utf-8",
        low_memory=False,
    )
    for c in [COL_FAV, COL_RT, COL_REP, COL_VIEW, COL_BM]:
        if c in df2.columns:
            df2[c] = pd.to_numeric(df2[c], errors="coerce").fillna(0).astype("Int64")
    if COL_DT in df2.columns:
        df2[COL_DT] = pd.to_datetime(df2[COL_DT], errors="coerce")
    return df2.dropna(subset=[COL_DT, COL_VIEW])


def save_rate_summary(df):
    """Print summary statistics of the bookmark save-rate.

    The save-rate is computed as bookmark_count divided by view_count.
    This function prints the mean and median of the save-rate and
    displays the top 5 tweets with the highest save-rate.

    Args:
        df: The tweets DataFrame.
    """
    import numpy as np

    r = (df[COL_BM] / df[COL_VIEW].replace(0, np.nan))
    print("== Save-Rate (Bookmark/View) ==")
    print(f"المتوسط: {r.mean():.6f} | الوسيط: {r.median():.6f}")
    top = (
        df.assign(save_rate=r)
        .sort_values("save_rate", ascending=False)
        [[COL_TEXT, COL_BM, COL_VIEW, "save_rate"]]
        .head(5)
    )
    top = top.assign(
        **{
            COL_TEXT: top[COL_TEXT]
            .fillna("")
            .str.replace(r"\s+", " ", regex=True)
            .str.slice(0, 120)
            + "…"
        }
    )
    print("\nأعلى 5 بالحفظ/المشاهدة:\n", top.to_string(index=False))


def urls_impact(df):
    """Print the impact of URLs on Engagement/View.

    Compares tweets with and without URLs by calculating the average
    engagement per view.

    Args:
        df: The tweets DataFrame.
    """
    import numpy as np

    if "urls" not in df.columns:
        df = _load_with_extra(["urls"])
    print("\n== أثر الروابط ==")
    has_url = df["urls"].fillna("").str.strip().str.len() > 0

    def metr(mask):
        sub = df[mask]
        er = (
            sub[[COL_RT, COL_REP, COL_FAV, COL_BM]].sum(axis=1) /
            sub[COL_VIEW].replace(0, np.nan)
        ).mean()
        return len(sub), er

    n1, er1 = metr(has_url)
    n0, er0 = metr(~has_url)
    print(f"بتحوي روابط: {n1} | متوسط Engagement/View: {er1:.6f}")
    print(f"بدون روابط:  {n0} | متوسط Engagement/View: {er0:.6f}")


def media_type_efficiency(df):
    """Print efficiency of each media type based on Engagement/View.

    Args:
        df: The tweets DataFrame.
    """
    import numpy as np

    if "media_type" not in df.columns:
        df = _load_with_extra(["media_type"])
    E = (
        df[[COL_RT, COL_REP, COL_FAV, COL_BM]].sum(axis=1) /
        df[COL_VIEW].replace(0, np.nan)
    )
    g = (
        pd.DataFrame({"media_type": df["media_type"].fillna("none"), "E": E})
        .groupby("media_type", observed=False)["E"]
        .agg(["count", "mean", "median"])
        .sort_values("mean", ascending=False)
    )
    print("\n== كفاءة نوع الوسيط (Engagement/View) ==")
    print(g.to_string())


def question_mark_effect(df):
    """Print impact of using a question mark on Replies/View.

    Args:
        df: The tweets DataFrame.
    """
    import numpy as np

    q = df[COL_TEXT].fillna("").str.contains(r"[\?؟]")

    def metr(mask):
        sub = df[mask]
        return (
            sub[COL_REP] / sub[COL_VIEW].replace(0, np.nan)
        ).mean(), len(sub)

    r1, n1 = metr(q)
    r0, n0 = metr(~q)
    print("\n== أثر علامة الاستفهام على Replies/View ==")
    print(f"سؤال: {n1} | Replies/View: {r1:.6f}")
    print(f"غير سؤال: {n0} | Replies/View: {r0:.6f}")


def hashtag_count_effect(df):
    """Print effect of hashtag density on Engagement/View.

    Args:
        df: The tweets DataFrame.
    """
    import numpy as np

    n = df[COL_TAGS].fillna("").str.count("#")
    buckets = pd.cut(n, bins=[-1, 0, 1, 9], labels=["0", "1", "2+"])
    E = (
        df[[COL_RT, COL_REP, COL_FAV, COL_BM]].sum(axis=1) /
        df[COL_VIEW].replace(0, np.nan)
    )
    out = (
        pd.DataFrame({"bucket": buckets, "E": E})
        .groupby("bucket", observed=False)["E"]
        .agg(["count", "mean", "median"])
    )
    print("\n== أثر كثافة الهاشتاقات على Engagement/View ==")
    print(out.to_string())


def text_length_buckets(df):
    """Print effect of tweet length on Engagement/View.

    Tweets are classified into three categories based on length:
    short (≤140 chars), medium (141–280 chars), and long (>280 chars).

    Args:
        df: The tweets DataFrame.
    """
    import numpy as np

    L = df[COL_TEXT].fillna("").str.len()
    labels = ["قصير (≤140)", "متوسط (141–280)", "طويل (>280)"]
    buckets = pd.cut(L, bins=[-1, 140, 280, 10_000], labels=labels)
    E = (
        df[[COL_RT, COL_REP, COL_FAV, COL_BM]].sum(axis=1) /
        df[COL_VIEW].replace(0, pd.NA)
    )
    out = (
        pd.DataFrame({"bucket": buckets, "E": E})
        .groupby("bucket", observed=False)["E"]
        .agg(["count", "mean", "median"])
    )
    print("\n== أثر طول النص على Engagement/View ==")
    print("المعايير: قصير ≤140 | متوسط 141–280 | طويل >280")
    print(out.to_string())


def video_bookmark_apriori(df):
    """Run Apriori analysis: Video ⇒ High Bookmark Rate.

    This function attempts to use mlxtend's apriori and association_rules
    to find whether having a video in the tweet leads to a higher
    bookmark rate. If mlxtend isn't available, it falls back to
    computing simple conditional probabilities.

    Args:
        df: The tweets DataFrame.
    """
    import numpy as np
    if "media_type" not in df.columns:
        df = _load_with_extra(["media_type"])
    has_video = df["media_type"].fillna("").str.contains("video", case=False, na=False)
    rate = (df[COL_BM] / df[COL_VIEW].replace(0, np.nan))
    thr = rate.median()
    bookmark_high = rate >= thr
    print("\n== Apriori: علاقة (فيديو ⇒ حفظ مرتفع) ==")
    try:
        from mlxtend.frequent_patterns import apriori, association_rules
        basket = pd.DataFrame({
            "has_video": has_video.astype(bool),
            "bookmark_high": bookmark_high.astype(bool),
        }).astype(bool)
        freq = apriori(basket, min_support=0.01, use_colnames=True)
        rules = association_rules(freq, metric="lift", min_threshold=1.0)
        def to_set(x): return set(x) if not isinstance(x, set) else x
        mask = rules["antecedents"].apply(to_set) == {"has_video"}
        mask &= rules["consequents"].apply(to_set) == {"bookmark_high"}
        r = rules[mask]
        if not r.empty:
            row = r.iloc[r["lift"].values.argmax()]
            print(f"support={row['support']:.4f} | confidence={row['confidence']:.4f} | lift={row['lift']:.4f}")
        else:
            print("لا توجد قاعدة قوية (حسب العتبات الحالية).")
    except Exception:
        # Simple alternative if mlxtend is unavailable
        p1 = (has_video & bookmark_high).sum() / has_video.sum() if has_video.sum() else float("nan")
        p0 = ((~has_video) & bookmark_high).sum() / (~has_video).sum() if (~has_video).sum() else float("nan")
        baseline = bookmark_high.mean()
        lift = p1 / baseline if baseline and baseline == baseline else float("nan")
        print(f"P(high|video)={p1:.4f} | P(high|no-video)={p0:.4f} | baseline={baseline:.4f} | lift≈{lift:.4f}")


def xgb_predict_view_increase(df):
    """Predict whether views will increase next week using a classifier.

    The function aggregates views weekly, constructs lagged features,
    trains an XGBoost classifier (or GradientBoosting if XGBoost isn't
    available), and prints the prediction for the next week's view trend.

    Args:
        df: The tweets DataFrame.
    """
    weekly = (
        df.set_index(COL_DT)[COL_VIEW]
        .sort_index()
        .resample('W').sum().to_frame('views')
    )
    weekly['lag1'] = weekly['views'].shift(1)
    weekly['lag2'] = weekly['views'].shift(2)
    weekly['lag3'] = weekly['views'].shift(3)
    weekly['roll3_mean'] = weekly['views'].rolling(3).mean()
    weekly['diff1'] = weekly['views'] - weekly['lag1']
    weekly['views_next'] = weekly['views'].shift(-1)
    weekly['increase_next'] = (
        (weekly['views_next'] > weekly['views']).fillna(False).astype(int)
    )
    data = weekly.dropna()
    if len(data) < 12:
        print("\n== تنبؤ XGBoost ==")
        print("بيانات أسبوعية غير كافية للتدريب (نحتاج ≥ 12 سطر).")
        return
    X = data[['views', 'lag1', 'lag2', 'lag3', 'roll3_mean', 'diff1']]
    y = data['increase_next']
    split = int(len(X) * 0.8)
    X_train, X_test = X.iloc[:split], X.iloc[split:]
    y_train, y_test = y.iloc[:split], y.iloc[split:]
    proba_supported = True
    try:
        from xgboost import XGBClassifier
        model = XGBClassifier(
            n_estimators=300, learning_rate=0.05, max_depth=3,
            subsample=0.9, colsample_bytree=0.9, reg_lambda=1.0,
            random_state=42, n_jobs=4, eval_metric='logloss',
        )
    except Exception:
        from sklearn.ensemble import GradientBoostingClassifier
        model = GradientBoostingClassifier(random_state=42)
        proba_supported = hasattr(model, 'predict_proba')
    model.fit(X_train, y_train)
    acc = (model.predict(X_test) == y_test).mean()
    print("\n== تنبؤ: هل ستزيد المشاهدات الأسبوع القادم؟ ==")
    print(f"دقة على مجموعة الاختبار: {acc:.3f} (حساب بسيط)")
    last = weekly.iloc[[-1]].copy()
    last_feat = last[['views', 'lag1', 'lag2', 'lag3', 'roll3_mean', 'diff1']]
    if last_feat.isna().any().any():
        print("لا تتوفر ميزات كافية لآخر أسبوع للتنبؤ.")
        return
    pred = model.predict(last_feat)[0]
    txt = "ستزيد" if pred == 1 else "لن تزيد"
    if proba_supported and hasattr(model, 'predict_proba'):
        p = float(model.predict_proba(last_feat)[0, 1])
        print(f"توقع الأسبوع القادم: {txt} | احتمال الزيادة ≈ {p:.3f}")
    else:
        print(f"توقع الأسبوع القادم: {txt}")


def predict_next_year_views(df):
    """Predict total views for the next year using a linear model.

    This function uses a simple linear regression on yearly totals to
    forecast the next year's total views. It prints the existing years
    and the prediction.

    Args:
        df: The tweets DataFrame.
    """
    yearly = (
        df.assign(year=df[COL_DT].dt.year)
        .groupby('year', as_index=False)[COL_VIEW]
        .sum()
        .sort_values('year')
        .reset_index(drop=True)
    )
    if len(yearly) < 2:
        print("\n== تنبؤ سنوي ==")
        print("بيانات سنوية غير كافية (نحتاج سنتين على الأقل).")
        return
    from sklearn.linear_model import LinearRegression
    import numpy as np
    X = yearly[['year']].values.astype('float64')
    y = yearly[COL_VIEW].values.astype('float64')
    model = LinearRegression()
    model.fit(X, y)
    next_year = int(yearly['year'].max()) + 1
    y_pred = float(model.predict([[next_year]])[0])
    last_views = float(yearly.iloc[-1][COL_VIEW])
    delta = y_pred - last_views
    label = "زيادة" if delta > 0 else ("انخفاض" if delta < 0 else "ثابت")
    print("\n== تنبؤ سنوي مبسّط ==")
    print("السنوات المتاحة:")
    for _, r in yearly.iterrows():
        print(f"- {int(r['year'])}: {int(r[COL_VIEW]):,} مشاهدة")
    print(f"\nتوقع {next_year}: {int(round(y_pred)):,} مشاهدة  |  {label} بمقدار {int(round(delta)):,}")


def main():
    df = load_df(DATA_PATH)
    # الوظائف الأصلية
    top10 = top10_by_interaction(df)
    print("=== أعلى 10 تغريدات تفاعلًا (retweet + view + reply + favorite) ===")
    print(top10.to_string(index=True))
    print()
    hour, hour_views, _ = best_view_hour(df)
    print("=== أكثر ساعة في اليوم حصداً للمشاهدات ===")
    print(f"الساعة الأفضل: {hour:02d}:00  |  مجموع المشاهدات فيها: {hour_views:,}")
    print()
    views_by_year, trend = year_views_trend(df)
    print("=== مجموع المشاهدات بالسنوات (2023–2025) ===")
    for _, r in views_by_year.iterrows():
        print(f"السنة {int(r['year'])}: {int(r[COL_VIEW]):,} مشاهدة")
    print("\nاتجاه المشاهدات سنة بسنة:")
    for t in trend:
        sign = "+" if t["diff"] > 0 else ""
        print(f"- من {t['from']} إلى {t['to']}: {t['label']} ({sign}{t['diff']:,})")
    # الوظائف الإضافية
    save_rate_summary(df)
    urls_impact(df)
    media_type_efficiency(df)
    question_mark_effect(df)
    hashtag_count_effect(df)
    text_length_buckets(df)
    video_bookmark_apriori(df)
    xgb_predict_view_increase(df)
    predict_next_year_views(df)


if __name__ == "__main__":
    main()
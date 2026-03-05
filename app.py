from flask import Flask, render_template, request
import numpy as np
from scipy.stats import t
from statistics import stdev
from scipy import stats

app = Flask(__name__)

def two_sample(a, b, alternative):

    xbar1 = np.mean(a)
    xbar2 = np.mean(b)

    sd1 = stdev(a)
    sd2 = stdev(b)

    n1 = len(a)
    n2 = len(b)

    alpha = 0.05/2
    df = n1 + n2 - 2

    se = np.sqrt((sd1**2)/(n1) + (sd2**2)/(n2))

    tcal = ((xbar1 - xbar2) - 0) / se

    if alternative == "two-sided":
        p_value = 2 * (1 - t.cdf(abs(tcal), df))
    elif alternative == "left":
        p_value = t.cdf(tcal, df)
    elif alternative == "right":
        p_value = 1 - t.cdf(tcal, df)

    scipy_result = stats.ttest_ind(a, b, alternative='two-sided', equal_var=False)

    return tcal, p_value, scipy_result.pvalue


@app.route("/", methods=["GET","POST"])
def home():

    result = None

    if request.method == "POST":

        sample1 = request.form["sample1"]
        sample2 = request.form["sample2"]
        alternative = request.form["alternative"]

        a = list(map(float, sample1.split(",")))
        b = list(map(float, sample2.split(",")))

        tcal, pval_manual, pval_scipy = two_sample(a,b,alternative)

        result = {
            "t_stat": tcal,
            "p_manual": pval_manual,
            "p_scipy": pval_scipy
        }

    return render_template("index.html", result=result)


if __name__ == "__main__":
    app.run(debug=True)
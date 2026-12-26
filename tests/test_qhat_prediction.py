"""Compare action scores with the public predictor on explicit one-hot rows."""
import numpy as np
import pytest

from woulda_coulda.minari_ope import N_ACTIONS, predict_qhat

Ridge = pytest.importorskip("sklearn.linear_model").Ridge


def reference(model, x):
    return np.stack([
        model.predict(np.column_stack((x, np.broadcast_to(e, (len(x), N_ACTIONS)))))
        for e in np.eye(N_ACTIONS)
    ], axis=1)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("intercept", [True, False])
def test_ridge_predictions(dtype, intercept):
    rng = np.random.default_rng(71)
    x = rng.normal(size=(40, 148 + N_ACTIONS)).astype(dtype)
    model = Ridge(fit_intercept=intercept).fit(x, rng.normal(size=40) + 3)
    states = x[::2, :-N_ACTIONS]
    expected = reference(model, states)
    actual = predict_qhat(model, states)
    assert actual.dtype == expected.dtype
    np.testing.assert_allclose(actual, expected, atol=1e-12, rtol=1e-12)


@pytest.mark.parametrize("states", [np.empty((0, 2)), np.ones((2, 3)),
                                    np.array([[0, np.nan]]), np.array([[np.inf, 0]])])
def test_ridge_rejects_invalid_states(states):
    model = Ridge().fit(np.ones((3, 2 + N_ACTIONS)), np.arange(3))
    with pytest.raises(ValueError):
        predict_qhat(model, states)


def test_predict_fallback():
    class CustomRidge(Ridge):
        def predict(self, x):
            return super().predict(x) + 10

    x = np.eye(2 + N_ACTIONS)
    for model in (CustomRidge().fit(x, x[:, 0]), Ridge().fit(x, x[:, :2])):
        states = x[:, :2]
        np.testing.assert_array_equal(predict_qhat(model, states), reference(model, states))

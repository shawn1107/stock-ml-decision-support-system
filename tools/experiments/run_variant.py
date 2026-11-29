"""以開關控制五項修正，再呼叫 Pipeline_clean.main()。
用法：python run_variant.py --fixes pivot,elig,cost -- <Pipeline_clean 參數>
"""
import sys, os
from dataclasses import replace
sys.path.insert(0, os.getcwd())
argv = sys.argv[1:]
sep = argv.index("--")
opts, rest = argv[:sep], argv[sep + 1:]
fixes = set()
if "--fixes" in opts:
    v = opts[opts.index("--fixes") + 1]
    fixes = set(x for x in v.split(",") if x and x != "none")
import pipeline_features, pipeline_backtest_report, pipeline_backtest_engine, pipeline_risk
pipeline_features.PIVOT_SETTINGS["confirmed"] = "pivot" in fixes
pipeline_backtest_report.ELIGIBILITY_SETTINGS["screening_only"] = "elig" in fixes
pipeline_backtest_engine.COST_SETTINGS["deduct_from_cash"] = "cost" in fixes
pipeline_risk.RULE_SETTINGS["neutral_confidence_note_penalty"] = "note" not in fixes
print(f"[variant] fixes={sorted(fixes)}", flush=True)
import os, pickle
dump_dir = None
if "--dump" in opts:
    dump_dir = opts[opts.index("--dump") + 1]
    os.makedirs(dump_dir, exist_ok=True)
    _orig_filter = pipeline_backtest_report.filter_suitable_symbols
    _orig_pf = pipeline_backtest_report.run_portfolio_backtest
    def _filter_hook(oos_df, config, investor_mode=False):
        oos_df.to_pickle(os.path.join(dump_dir, "oos_df.pkl"))
        res = _orig_filter(oos_df, config, investor_mode=investor_mode)
        pickle.dump(res, open(os.path.join(dump_dir, "eligibility.pkl"), "wb"))
        return res
    _pf_count = [0]
    def _pf_hook(**kw):
        res = _orig_pf(**kw)
        if _pf_count[0] == 0:
            pickle.dump({k: v for k, v in kw.items()}, open(os.path.join(dump_dir, "pf_inputs.pkl"), "wb"))
            pickle.dump(res, open(os.path.join(dump_dir, "pf_result.pkl"), "wb"))
        _pf_count[0] += 1
        return res
    pipeline_backtest_report.filter_suitable_symbols = _filter_hook
    pipeline_backtest_report.run_portfolio_backtest = _pf_hook
if "--seed" in opts:
    import pipeline_data
    pipeline_data.CONFIG.random_state = int(opts[opts.index("--seed") + 1])
    print(f"[variant] random_state={pipeline_data.CONFIG.random_state}", flush=True)
if "--algo" in opts:
    algo = opts[opts.index("--algo") + 1]
    import pipeline_backtest_engine as _eng
    from sklearn.ensemble import HistGradientBoostingRegressor
    from lightgbm import LGBMRegressor
    _orig_build = _eng.build_model_pipeline
    base_rs = None
    def _build(**kw):
        pipe = _orig_build(**kw)
        rs = kw.get("random_state", 0)
        import pipeline_data
        off = rs - pipeline_data.CONFIG.random_state
        role = "safety" if off < 1000 else ("return" if off < 2000 else "return20d")
        swap = (algo in ("hgb_ret", "lgbm_ret") and role == "return") or algo == "lgbm_all"
        if swap:
            if algo == "hgb_ret":
                est = HistGradientBoostingRegressor(max_iter=600, max_depth=6, min_samples_leaf=8,
                                                    learning_rate=0.06, l2_regularization=0.03, random_state=rs)
            elif algo == "lgbm_ret":
                est = LGBMRegressor(n_estimators=600, learning_rate=0.03, num_leaves=31, max_depth=6,
                                    min_child_samples=50, random_state=rs, n_jobs=1, verbose=-1)
            else:
                est = LGBMRegressor(n_estimators=300, learning_rate=0.03, num_leaves=15, max_depth=4,
                                    min_child_samples=100, reg_lambda=5.0, random_state=rs, n_jobs=1, verbose=-1)
            pipe.steps[-1] = (pipe.steps[-1][0], est)
        return pipe
    _eng.build_model_pipeline = _build
    print(f"[variant] algo={algo}", flush=True)
import Pipeline_clean

_run_backtest_mode = Pipeline_clean.run_backtest_mode


def _run_eligibility_variant(config, **kwargs):
    return _run_backtest_mode(replace(config, use_symbol_eligibility_filter=True), **kwargs)


Pipeline_clean.run_backtest_mode = _run_eligibility_variant
sys.argv = ["Pipeline_clean.py"] + rest
Pipeline_clean.main()

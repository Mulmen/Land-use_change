from model import ModelConfig, default_parameters, run_scenario


def smoke_tests():
    cfg = ModelConfig()
    landuses, forests = default_parameters()

    df = run_scenario(cfg, landuses, forests, scenario="D", zone="Gotaland", bonitet_from=10, bonitet_to=10)
    assert df.loc[df["Year"] == 1, "dC_total_kgC_ha"].iloc[0] < 0

    df2 = run_scenario(cfg, landuses, forests, scenario="H", zone="Gotaland", bonitet_from=10, bonitet_to=10)
    assert df2["CO2e_cum_kgCO2_ha"].iloc[-1] < 0


if __name__ == "__main__":
    smoke_tests()
    print("OK")

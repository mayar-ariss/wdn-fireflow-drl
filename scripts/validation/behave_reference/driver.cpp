// Behave reference outputs for tests/test_fire_chain.py (wds/fire/surface.py parity).
//
// Behave (US Forest Service Missoula Fire Lab, public domain): github.com/firelab/behave
// Build against its src/behave and write the CSV the test reads:
//
//   cd behave/src/behave
//   clang++ -std=c++17 -O2 -w -I. $(ls *.cpp | grep -v client.cpp) \
//       <repo>/scripts/validation/behave_reference/driver.cpp -o behave_ref
//   ./behave_ref | awk 'NR == 1 || NR % 7 == 2' \
//       > <repo>/scripts/validation/behave_reference/surface_reference.csv
//
// The awk keeps the header and every 7th case (472 of 3,300; 7 is coprime with the 30-case inner loop) to keep the file small.
#include <cstdio>
#include "fuelModels.h"
#include "surface.h"
int main() {
    FuelModels fm;
    Surface s(fm);
    int models[] = {1, 2, 3, 4, 8, 101, 102, 103, 104, 121, 122, 141, 142, 145, 161, 162, 165, 181, 183, 186, 188, 201};
    double moist[][5] = {{0.03,0.04,0.05,0.30,0.60},{0.06,0.07,0.08,0.60,0.90},{0.09,0.10,0.11,0.90,1.20},{0.12,0.13,0.14,1.20,1.50},{0.06,0.07,0.08,0.75,1.00}};
    double winds[] = {0.0, 2.0, 5.0, 10.0, 20.0};   // mph
    int modes[] = {0, 1};                             // midflame, 20-ft
    double slopes[] = {0.0, 20.0};                    // percent
    double wdirs[] = {0.0, 90.0};
    printf("fm,m1,m10,m100,mh,mw,wind_mph,wind_mode,slope_pct,wind_dir,ros_ftmin,back_ftmin,flank_ftmin,lb,ib_btuftps,fl_ft,ir_btuft2min,dir_max,waf_midflame_mph\n");
    for (int m : models) for (auto &mo : moist) for (double w : winds) for (int md : modes) for (double sl : slopes) for (double wd : wdirs) {
        if (sl == 0.0 && wd != 0.0) continue;
        s.updateSurfaceInputs(m, mo[0], mo[1], mo[2], mo[3], mo[4], FractionUnits::Fraction, w, SpeedUnits::MilesPerHour,
            (WindHeightInputMode::WindHeightInputModeEnum)md, wd, WindAndSpreadOrientationMode::RelativeToUpslope, sl, SlopeUnits::Percent, 0.0,
            0.0, FractionUnits::Fraction, 0.0, LengthUnits::Feet, 0.0, FractionUnits::Fraction);
        s.doSurfaceRunInDirectionOfMaxSpread();
        printf("%d,%g,%g,%g,%g,%g,%g,%d,%g,%g,%.10g,%.10g,%.10g,%.10g,%.10g,%.10g,%.10g,%.10g,%.10g\n", m, mo[0], mo[1], mo[2], mo[3], mo[4], w, md, sl, wd,
            s.getSpreadRate(SpeedUnits::FeetPerMinute), s.getBackingSpreadRate(SpeedUnits::FeetPerMinute), s.getFlankingSpreadRate(SpeedUnits::FeetPerMinute),
            s.getFireLengthToWidthRatio(), s.getFirelineIntensity(FirelineIntensityUnits::BtusPerFootPerSecond), s.getFlameLength(LengthUnits::Feet),
            s.getReactionIntensity(HeatSourceAndReactionIntensityUnits::BtusPerSquareFootPerMinute), s.getDirectionOfMaxSpread(),
            s.getMidflameWindspeed(SpeedUnits::MilesPerHour));
    }
    return 0;
}

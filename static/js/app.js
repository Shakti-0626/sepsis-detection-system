/**
 * Sepsis Disease Detection System - Clinical Dashboard Client Script
 * Handles:
 * - Patient presets injection
 * - Real-time Mean Arterial Pressure (MAP) estimation
 * - Real-time Shock Index tracking
 */

document.addEventListener('DOMContentLoaded', () => {
    const hrInput = document.getElementById('inputHR');
    const sbpInput = document.getElementById('inputSBP');
    const dbpInput = document.getElementById('inputDBP');
    const mapInput = document.getElementById('inputMAP');
    const shockBadge = document.getElementById('liveShockIndexBadge');

    // Preset data map
    const presets = {
        normal: {
            Age: 45, ICULOS: 8, HR: 74, O2Sat: 98.5, Temp: 36.8,
            SBP: 124, DBP: 78, MAP: 93.3, Resp: 15, WBC: 6.8,
            Platelets: 240, Creatinine: 0.9, Lactate: 1.1, Bilirubin: 0.6, Glucose: 98
        },
        borderline: {
            Age: 64, ICULOS: 28, HR: 94, O2Sat: 94.0, Temp: 38.1,
            SBP: 104, DBP: 66, MAP: 78.7, Resp: 21, WBC: 12.8,
            Platelets: 165, Creatinine: 1.5, Lactate: 2.1, Bilirubin: 1.1, Glucose: 145
        },
        sepsis: {
            Age: 72, ICULOS: 48, HR: 122, O2Sat: 89.0, Temp: 39.4,
            SBP: 82, DBP: 46, MAP: 58.0, Resp: 28, WBC: 19.5,
            Platelets: 75, Creatinine: 2.9, Lactate: 4.6, Bilirubin: 2.6, Glucose: 192
        }
    };

    // Preset buttons event listener
    document.querySelectorAll('.preset-btn').forEach(btn => {
        btn.addEventListener('click', (e) => {
            const presetKey = btn.getAttribute('data-preset');
            const data = presets[presetKey];
            if (data) {
                Object.keys(data).forEach(key => {
                    const input = document.getElementById('input' + key);
                    if (input) {
                        input.value = data[key];
                    }
                });
                updateLiveVitals();
            }
        });
    });

    // Real-time recalculation of MAP and Shock Index
    function updateLiveVitals() {
        const hr = parseFloat(hrInput ? hrInput.value : 0);
        const sbp = parseFloat(sbpInput ? sbpInput.value : 0);
        const dbp = parseFloat(dbpInput ? dbpInput.value : 0);

        // Auto-calculate MAP if valid SBP & DBP
        if (sbp > 0 && dbp > 0 && mapInput) {
            const calcMap = ((sbp + 2 * dbp) / 3).toFixed(1);
            // Only update MAP if user hasn't explicitly overwritten with something wildly different
            if (!mapInput.dataset.manualEdit) {
                mapInput.value = calcMap;
            }
        }

        // Calculate Shock Index
        if (hr > 0 && sbp > 0 && shockBadge) {
            const si = (hr / sbp).toFixed(2);
            shockBadge.innerText = `Shock Index: ${si}`;
            shockBadge.className = 'badge border ';
            if (si >= 0.9) {
                shockBadge.classList.add('bg-danger-subtle', 'text-danger', 'border-danger');
            } else if (si >= 0.7) {
                shockBadge.classList.add('bg-warning-subtle', 'text-warning', 'border-warning');
            } else {
                shockBadge.classList.add('bg-success-subtle', 'text-success', 'border-success');
            }
        }
    }

    if (mapInput) {
        mapInput.addEventListener('input', () => {
            mapInput.dataset.manualEdit = "true";
        });
    }

    document.querySelectorAll('.vital-calc').forEach(elem => {
        elem.addEventListener('input', updateLiveVitals);
    });

    // Initial run
    updateLiveVitals();
});

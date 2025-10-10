// --- Generate main simulated data ---
const N = 200;
const X = Array.from({length:N}, (_,i)=> i*10/(N-1));
const y_true = X.map(x => Math.sin(x) + 0.3*x);
const y = y_true.map(v => v + (Math.random()-0.5)*1);

// --- Polynomial regression helpers ---
function polyFit(x, y, degree) {
    const Xmat = x.map(xi => Array.from({length: degree+1}, (_, j) => Math.pow(xi, j)));
    const Xt = math.transpose(Xmat);
    const XtX = math.multiply(Xt, Xmat);
    const Xty = math.multiply(Xt, y);
    const beta = math.multiply(math.inv(XtX), Xty);
    return beta;
}

function polyPredict(beta, x) {
    return x.map(xi => beta.reduce((sum, b, j) => sum + b * Math.pow(xi, j), 0));
}

// --- Compute metrics ---
function computeMetrics(y, y_pred) {
    const residuals = y.map((yi,i)=> yi - y_pred[i]);
    const ss_res = math.sum(residuals.map(r=>r**2));
    const mean_y = math.mean(y);
    const ss_tot = math.sum(y.map(yi=> (yi - mean_y)**2));
    const r2 = 1 - ss_res/ss_tot;
    const rmse = Math.sqrt(ss_res / y.length);
    return {residuals, r2, rmse};
}

// --- Cubic spline approximation ---
function cubicSpline(x, y, knots) {
    const x_min = Math.min(...x);
    const x_max = Math.max(...x);
    const step = (x_max - x_min)/(knots+1);
    const knot_positions = [];
    for(let i=1;i<=knots;i++) knot_positions.push(x_min + i*step);
    const all_knots = [x_min, ...knot_positions, x_max];

    const y_pred = x.map(xi => {
        let seg_idx = all_knots.length-2;
        for(let j=0;j<all_knots.length-1;j++){
            if(xi >= all_knots[j] && xi <= all_knots[j+1]) { seg_idx = j; break; }
        }
        const seg_start = all_knots[seg_idx];
        const seg_end = all_knots[seg_idx+1];
        const idxs = x.map((v, idx)=> (v>=seg_start && v<=seg_end) ? idx : -1).filter(idx=> idx>=0);
        const X_seg = idxs.map(idx=> x[idx]);
        const y_seg = idxs.map(idx=> y[idx]);
        const beta = polyFit(X_seg, y_seg, 3);
        return beta.reduce((sum,b,j)=> sum + b*Math.pow(xi,j),0);
    });
    return y_pred;
}

// --- Natural spline approximation ---
function naturalSpline(x, y, knots) {
    const y_pred = cubicSpline(x, y, knots);
    const x_min = Math.min(...x);
    const x_max = Math.max(...x);
    return y_pred.map((yi, i) => {
        if(x[i] < x_min) return y[0];
        if(x[i] > x_max) return y[y.length-1];
        return yi;
    });
}

// --- Update main plots ---
function updatePlots() {
    const degree = parseInt(document.getElementById('degree').value);
    const modelType = document.getElementById('model_type').value;
    const knots = parseInt(document.getElementById('knots').value);

    let y_pred = [];

    if(modelType==='ols'){
        const beta = polyFit(X, y, 1);
        y_pred = polyPredict(beta, X);
    } else if(modelType==='poly'){
        const beta = polyFit(X, y, degree);
        y_pred = polyPredict(beta, X);
    } else if(modelType==='spline'){
        y_pred = cubicSpline(X, y, knots);
    } else if(modelType==='natural'){
        y_pred = naturalSpline(X, y, knots);
    }

    const {residuals, r2, rmse} = computeMetrics(y, y_pred);

    // Update metrics table
    const table = document.getElementById('metrics_table');
    table.innerHTML = `
        <tr><td>R²</td><td>${r2.toFixed(3)}</td></tr>
        <tr><td>RMSE</td><td>${rmse.toFixed(3)}</td></tr>
    `;

    // Knot lines for main fit plot
    const x_min = Math.min(...X);
    const x_max = Math.max(...X);
    const step = (x_max - x_min)/(knots+1);
    const knot_positions = Array.from({length:knots}, (_,i)=> x_min + (i+1)*step);

    const knot_lines = knot_positions.map(k => ({
        x: [k,k],
        y: [Math.min(...y), Math.max(...y)],
        mode:'lines',
        line:{dash:'dot', color:'gray'},
        showlegend:false
    }));

    // --- Fit plot ---
    Plotly.newPlot('fit_plot', [
        {x:X, y:y, mode:'markers', name:'Data'},
        {x:X, y:y_pred, mode:'lines', name:'Fitted'},
        ...knot_lines
    ], {margin: { t: 30 }});

    // --- Residual plot ---
    const maxResidual = Math.max(...residuals.map(r => Math.abs(r)));
    const colors = residuals.map(r => {
        const intensity = Math.min(1, Math.abs(r)/maxResidual);
        const red = Math.floor(255 * intensity);
        return `rgb(${red}, 0, 0)`;
    });

    Plotly.newPlot('residual_plot', [
        {
            x: y_pred,
            y: residuals,
            mode: 'markers',
            marker: {color: colors, size:8},
            name:'Residuals'
        }
    ], {
        margin:{t:30},
        xaxis:{title:'Predicted Y'},
        yaxis:{title:'Residuals'}
    });
}

// --- Side-by-side comparison plot ---
function updateSideBySidePlot() {
    const degree = parseInt(document.getElementById('degree').value);
    const knots = parseInt(document.getElementById('knots').value);

    const N_sim = 200;
    const X_sim = Array.from({length:N_sim}, (_,i)=> i*10/(N_sim-1));
    const y_true_sim = X_sim.map(x => Math.sin(x) + 0.2*x);
    const y_sim = y_true_sim.map(v => v + (Math.random()-0.5)*0.8);

    const beta_poly = polyFit(X_sim, y_sim, degree);
    const y_poly = polyPredict(beta_poly, X_sim);
    const y_spline = cubicSpline(X_sim, y_sim, knots);

    const x_min = Math.min(...X_sim);
    const x_max = Math.max(...X_sim);
    const step = (x_max - x_min)/(knots+1);
    const knot_positions = Array.from({length:knots}, (_,i)=> x_min + (i+1)*step);
    const knot_lines = knot_positions.map(k => ({
        x: [k,k],
        y: [Math.min(...y_sim), Math.max(...y_sim)],
        mode:'lines',
        line:{dash:'dot', color:'gray'},
        showlegend:false
    }));

    // --- No spline plot ---
    Plotly.newPlot('no_spline_plot', [
        {x:X_sim, y:y_sim, mode:'markers', name:'Data'},
        {x:X_sim, y:y_poly, mode:'lines', name:'Polynomial Fit', line:{color:'blue'}}
    ], {margin:{t:30}, xaxis:{title:'X'}, yaxis:{title:'Y'}});

    // --- With spline plot ---
    Plotly.newPlot('with_spline_plot', [
        {x:X_sim, y:y_sim, mode:'markers', name:'Data'},
        {x:X_sim, y:y_spline, mode:'lines', name:'Cubic Spline', line:{color:'red'}},
        ...knot_lines
    ], {margin:{t:30}, xaxis:{title:'X'}, yaxis:{title:'Y'}});
}

// --- Event listeners ---
document.getElementById('degree').addEventListener('change', () => {
    updatePlots();
    updateSideBySidePlot();
});
document.getElementById('model_type').addEventListener('change', updatePlots);
document.getElementById('knots').addEventListener('input', () => {
    updatePlots();
    updateSideBySidePlot();
});

// --- B-spline basis (cubic) using Cox–de Boor ---
function buildBSplineBasis(x, knots, degree=3){
    const k = degree;
    const allKnots = [
        ...Array(k).fill(knots[0]),
        ...knots,
        ...Array(k).fill(knots[knots.length-1])
    ];

    function coxDeBoor(xi, i, k, t){
        if(k===0) return (t[i]<=xi && xi<t[i+1]) ? 1 : 0;
        const left = ((xi - t[i]) / (t[i+k]-t[i] || 1e-10)) * coxDeBoor(xi, i, k-1, t);
        const right = ((t[i+k+1]-xi) / (t[i+k+1]-t[i+1] || 1e-10)) * coxDeBoor(xi, i+1, k-1, t);
        return left + right;
    }

    const B = [];
    for(let xi of x){
        const row = [];
        for(let i=0; i<allKnots.length - k -1; i++){
            row.push(coxDeBoor(xi, i, k, allKnots));
        }
        B.push(row);
    }
    return B;
}

// --- Fit P-spline (penalty on 2nd differences) ---
function fitPSpline(x, y, knots, lambda=10){
    const B = buildBSplineBasis(x, knots);
    const Bt = math.transpose(B);
    const BtB = math.multiply(Bt, B);

    const nBasis = B[0].length;
    const D = math.zeros(nBasis-2, nBasis)._data;
    for(let i=0; i<nBasis-2; i++){
        D[i][i] = 1;
        D[i][i+1] = -2;
        D[i][i+2] = 1;
    }
    const P = math.multiply(lambda, math.multiply(math.transpose(D), D));

    const BtB_pen = math.add(BtB, P);
    const BtY = math.multiply(Bt, y);
    const coef = math.multiply(math.inv(BtB_pen), BtY);
    return coef;
}

// --- Predict using P-spline coefficients ---
function predictPSpline(coef, x, knots){
    const B = buildBSplineBasis(x, knots);
    return B.map(row => row.reduce((sum,b,i)=> sum+coef[i]*b,0));
}

// --- Update smoothing/P-spline demo ---
function updateSmoothingDemo(){
    const lambda = parseFloat(document.getElementById('spline_lambda').value);
    const nKnots = parseInt(document.getElementById('spline_knots').value);

    const x_min = Math.min(...X);
    const x_max = Math.max(...X);
    const step = (x_max - x_min)/(nKnots+1);
    const knots = Array.from({length:nKnots}, (_,i)=> x_min + (i+1)*step);

    const coefSmooth = fitPSpline(X, y, knots, lambda);
    const ySmooth = predictPSpline(coefSmooth, X, knots);

    const coefP = fitPSpline(X, y, knots, lambda*0.5);
    const yP = predictPSpline(coefP, X, knots);

    const knotLines = knots.map(k => ({
        x:[k,k],
        y:[Math.min(...y), Math.max(...y)],
        mode:'lines',
        line:{dash:'dot', color:'gray'},
        showlegend:false
    }));

    Plotly.newPlot('spline_demo_plot', [
        {x:X, y:y, mode:'markers', name:'Data'},
        {x:X, y:ySmooth, mode:'lines', name:'Smoothing Spline', line:{color:'green', width:3}},
        {x:X, y:yP, mode:'lines', name:'P-Spline', line:{color:'orange', width:3, dash:'dash'}},
        ...knotLines
    ], {
        margin:{t:30},
        xaxis:{title:'X'},
        yaxis:{title:'Y'}
    });
}

// --- Event listeners for smoothing/P-spline ---
document.getElementById('spline_lambda').addEventListener('input', updateSmoothingDemo);
document.getElementById('spline_knots').addEventListener('input', updateSmoothingDemo);

// Update displayed slider values
const splineKnotsSlider = document.getElementById('spline_knots');
const splineKnotsVal = document.getElementById('spline_knots_val');
splineKnotsSlider.addEventListener('input', () => { splineKnotsVal.textContent = splineKnotsSlider.value; });

const splineLambdaSlider = document.getElementById('spline_lambda');
const splineLambdaVal = document.getElementById('spline_lambda_val');
splineLambdaSlider.addEventListener('input', () => { splineLambdaVal.textContent = splineLambdaSlider.value; });

// --- Initial plots ---
updatePlots();
updateSideBySidePlot();
updateSmoothingDemo();


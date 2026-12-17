%% ========================================================================
%  Split Collaborative IAEFLN (Split C-IAEFLN)
%  positive / negative input split applied to the collaborative IAEFLN,
%  with SEPARATE NLMS normalisation of the linear and nonlinear branches
%
%  IAEFLN: S. S. Bhattacharjee and N. V. George, IEEE TCAS-II, 67(12),
%          3542-3546, 2020.
%  Collaborative structure: D. Comminiello et al., IEEE TASLP, 2013.
%
%  Every tap x(n-k) goes to ONE half (x > 0 -> positive, x <= 0 -> negative)
%
%  LINEAR BRANCH (split slopes):
%    xL  = [1, x+(n), ..., x+(n-N+1), x-(n), ..., x-(n-N+1)]
%          x+ = x for positive taps (else 0), x- = x for negative taps
%    yL  = wL * xL'
%  NONLINEAR BRANCH (split IAEFLN expansion):
%    f_pos,i = e^{-a_pos,i |x|} sin/cos(b pi x)   for positive taps, else 0
%    f_neg,i = e^{-a_neg,i |x|} sin/cos(b pi x)   for negative taps, else 0
%    f   = [f_pos, f_neg],   yNL = wNL * f'
%    each basis function has one decay rate per side (a_pos,i and a_neg,i)
%  OUTPUT:
%    y = yL + lambda * yNL,   lambda = 1/(1 + exp(-v))
%
%  ERRORS:
%    e   = d - (yL + lambda*yNL)   trains wL and v
%    eNL = d - (yL + yNL)          trains wNL, a_pos, a_neg
%
%  UPDATES
%    Case I  (LMS):  wL += mu_w e xL,  wNL += mu_w eNL f,  a += mu_a eNL rho
%    Case II (NLMS, separate normalisation, NOT joint):
%                    wL  += mu_w e   xL / (xL xL' + eta_w)
%                    wNL += mu_w eNL f  / (f f'   + eta_w)
%                    a   += (mu_a eNL rho) ./ (rho.^2 + eta_a)
%    rho = -|x| .* f .* wNL   (zero for masked terms)
%    v  += mu_v/(r + eps_r) * e * yNL * lambda*(1-lambda),  |v| <= v_max
%
%  NOTE: the unsplit C-IAEFLN with separate normalisation can collapse
%  (lambda -> 0) in long Case II runs. The split version did not in tests,
%  but the minimum lambda is printed for every trial so you can check.
%
%  Requires MATLAB R2016b+ and awgn (Communications Toolbox).
%% ========================================================================
clc; clear; close all;

%% --------------------------- Choose the case ----------------------------
%  1 : Case I  - time-varying nonlinearity (eqs. 26-28), LMS
%  2 : Case II - nonlinearity with memory (eq. 29), NLMS
%  3 : linear FIR system, NLMS
case_no = 1;

compare_with_ciaefln = true;   % also run the unsplit C-IAEFLN on same data

%% ----------------------------- Parameters ------------------------------
no_of_trials = 10;
N      = 10;
a_init = 0;

switch case_no
    case 1
        B        = 2;
        seg_len  = 1e5;     % paper: 6e6 per part
        n_total  = 3*seg_len;
        use_nlms = false;
        mu_w     = 0.01;    % paper, Case I
        mu_a     = 0.001;   % paper, Case I
        len_s    = 500;
    case 2
        B        = 1;
        n_total  = 4e5;
        use_nlms = true;
        mu_w     = 8e-4;    % paper, Case II
        mu_a     = 5e-4;    % paper, Case II
        len_s    = 200;
    case 3
        B        = 1;
        n_total  = 2e5;
        use_nlms = true;
        mu_w     = 0.05;
        mu_a     = 0.02;
        len_s    = 200;
    otherwise
        error('case_no must be 1, 2 or 3');
end

eta_w = 1e-3;
eta_a = 0.1;

% mixing parameter
v_init = 0;                 % lambda = 0.5 at start
mu_v   = 0.5;
beta   = 0.9;
eps_r  = 1e-3;
v_max  = 4;                 % lambda in [0.018, 0.982]

M_f  = 2*B*N;               % expanded terms per side
Bv   = (1:B)';

% split filter sizes
M_L_split  = 1 + 2*N;       % bias + positive taps + negative taps
M_NL_split = 2*M_f;         % positive + negative expansions
% unsplit reference sizes
M_L  = 1 + N;

rng(100);
h_lin = randn(1, N) .* exp(-0.5*(0:N-1));
h_lin = h_lin / norm(h_lin);

mse_sc  = zeros(1, n_total);    % split C-IAEFLN
mse_c   = zeros(1, n_total);    % unsplit C-IAEFLN (reference)
lam_sc  = zeros(1, n_total);
lam_c   = zeros(1, n_total);

sel = [1 11 21 23 31];
sel = sel(sel <= M_f);
hist_step = 100;
n_hist = floor(n_total/hist_step);

%% ---------------------------- Trials loop ------------------------------
for itr = 1:no_of_trials

    clc;
    fprintf('Split C-IAEFLN  Case %d  Independent Trial No: %d of %d\n', ...
            case_no, itr, no_of_trials);
    rng(itr);

    %% Input and unknown system
    x = rand(1, n_total) - 0.5;

    switch case_no
        case 1
            p  = zeros(1, n_total);
            iA = 1:seg_len;
            iB = seg_len+1:2*seg_len;
            iC = 2*seg_len+1:3*seg_len;

            xa = x(iA);                               % Part A, eq. (26)
            r0 = 1.5*xa - 0.3*xa.^2;
            th = 0.5*ones(size(r0));  th(r0 > 0) = 4;
            p(iA) = 2*(1 ./ (1 + exp(-th.*r0)) - 0.5);

            vv = 0.1;                                 % Part B, eq. (27)
            xb = x(iB);  ab = abs(xb);
            pb = sign(xb);
            k1 = ab <= vv;
            k2 = ab > vv & ab <= 2*vv;
            pb(k1) = (2/(3*vv)) * xb(k1);
            pb(k2) = sign(xb(k2)) .* (3 - (2 - ab(k2)/vv).^2) / 3;
            p(iB) = pb;

            xc = x(iC);                               % Part C, eq. (28)
            p(iC) = exp(xc/2) .* (sin(pi*xc) + 0.3*sin(3*pi*xc) + 0.1*sin(5*pi*xc));

        case 2
            x4 = [zeros(1, 4), x(1:end-4)];          % eq. (29)
            p  = 0.6*sin(pi*x).^3 - 2 ./ (x.^3 + 2) - 0.1*cos(4*pi*x4) + 1.125;

        case 3
            p = filter(h_lin, 1, x);
    end

    d = awgn(p, 30, 'measured');

    %% Initialisation - split C-IAEFLN
    wL    = zeros(1, M_L_split);
    wNL   = zeros(1, M_NL_split);
    a_pos = a_init * ones(1, M_f);
    a_neg = a_init * ones(1, M_f);
    v     = v_init;
    r     = 0;

    %% Initialisation - unsplit C-IAEFLN (reference, separate normalisation)
    wL_c  = zeros(1, M_L);
    wNL_c = zeros(1, M_f);
    a_c   = a_init * ones(1, M_f);
    v_c   = v_init;
    r_c   = 0;

    %% Buffers and storage
    buf  = zeros(1, N);
    M2   = zeros(2*B, N);
    e2_sc = zeros(1, n_total);
    e2_c  = zeros(1, n_total);
    lh_sc = zeros(1, n_total);
    lh_c  = zeros(1, n_total);
    a_pos_h = zeros(numel(sel), n_hist);
    a_neg_h = zeros(numel(sel), n_hist);
    hcnt = 0;

    for i = 1:n_total

        %% Tap-delay line and common expansion pieces
        buf = [x(i), buf(1:end-1)];
        Arg = pi * Bv * buf;
        M2(1:2:end, :) = sin(Arg);
        M2(2:2:end, :) = cos(Arg);
        trig   = reshape(M2.', 1, []);       % [s1 c1 ... sB cB]
        absrep = repmat(abs(buf), 1, 2*B);

        %% ===================== Split C-IAEFLN ========================
        m_pos = double(buf >  0);
        m_neg = double(buf <= 0);
        mrep_pos = repmat(m_pos, 1, 2*B);
        mrep_neg = repmat(m_neg, 1, 2*B);

        % linear branch: separate slopes for x > 0 and x <= 0
        xL = [1, buf .* m_pos, buf .* m_neg];

        % nonlinear branch: split IAEFLN expansion
        f_pos = exp(-a_pos .* absrep) .* trig .* mrep_pos;
        f_neg = exp(-a_neg .* absrep) .* trig .* mrep_neg;
        f     = [f_pos, f_neg];

        lambda = 1 / (1 + exp(-v));
        yL  = wL  * xL.';
        yNL = wNL * f.';

        e   = d(i) - (yL + lambda*yNL);      % overall error
        eNL = d(i) - (yL + yNL);             % error of the full split IAEFLN

        % gradients w.r.t. each decay rate (old weights, masked terms = 0)
        rho_pos = -absrep .* f_pos .* wNL(1:M_f);
        rho_neg = -absrep .* f_neg .* wNL(M_f+1:end);

        if use_nlms
            % separate normalisation of the two branches (no joint norm)
            wL    = wL  + mu_w * e   * xL / (xL*xL.' + eta_w);
            wNL   = wNL + mu_w * eNL * f  / (f*f.'   + eta_w);
            a_pos = a_pos + (mu_a * eNL * rho_pos) ./ (rho_pos.^2 + eta_a);
            a_neg = a_neg + (mu_a * eNL * rho_neg) ./ (rho_neg.^2 + eta_a);
        else
            wL    = wL  + mu_w * e   * xL;
            wNL   = wNL + mu_w * eNL * f;
            a_pos = a_pos + mu_a * eNL * rho_pos;
            a_neg = a_neg + mu_a * eNL * rho_neg;
        end

        % mixing parameter
        r = beta*r + (1 - beta)*yNL^2;
        v = v + (mu_v/(r + eps_r)) * e * yNL * lambda*(1 - lambda);
        v = min(max(v, -v_max), v_max);

        e2_sc(i) = e^2;
        lh_sc(i) = lambda;

        %% ============ Unsplit C-IAEFLN (reference, sep. norm) ==========
        if compare_with_ciaefln
            xLc   = [1, buf];
            fc    = exp(-a_c .* absrep) .* trig;
            lam_r = 1 / (1 + exp(-v_c));
            yLc   = wL_c  * xLc.';
            yNLc  = wNL_c * fc.';
            ec    = d(i) - (yLc + lam_r*yNLc);
            eNLc  = d(i) - (yLc + yNLc);
            rhoc  = -absrep .* fc .* wNL_c;
            if use_nlms
                wL_c  = wL_c  + mu_w * ec   * xLc / (xLc*xLc.' + eta_w);
                wNL_c = wNL_c + mu_w * eNLc * fc  / (fc*fc.'   + eta_w);
                a_c   = a_c   + (mu_a * eNLc * rhoc) ./ (rhoc.^2 + eta_a);
            else
                wL_c  = wL_c  + mu_w * ec   * xLc;
                wNL_c = wNL_c + mu_w * eNLc * fc;
                a_c   = a_c   + mu_a * eNLc * rhoc;
            end
            r_c = beta*r_c + (1 - beta)*yNLc^2;
            v_c = v_c + (mu_v/(r_c + eps_r)) * ec * yNLc * lam_r*(1 - lam_r);
            v_c = min(max(v_c, -v_max), v_max);
            e2_c(i) = ec^2;
            lh_c(i) = lam_r;
        end

        if mod(i, hist_step) == 0
            hcnt = hcnt + 1;
            a_pos_h(:, hcnt) = a_pos(sel).';
            a_neg_h(:, hcnt) = a_neg(sel).';
        end
    end

    mse_sc = mse_sc + e2_sc / no_of_trials;
    mse_c  = mse_c  + e2_c  / no_of_trials;
    lam_sc = lam_sc + lh_sc / no_of_trials;
    lam_c  = lam_c  + lh_c  / no_of_trials;

    % lambda monitor: a value far below 0.5 late in a run signals collapse
    fprintf('  min lambda after first 10%%: split = %.3f', ...
            min(lh_sc(ceil(0.1*n_total):end)));
    if compare_with_ciaefln
        fprintf(', unsplit = %.3f', min(lh_c(ceil(0.1*n_total):end)));
    end
    fprintf('\n');
end

%% ------------------------------ Smoothing ------------------------------
disp('Please Wait! Smoothing Operation is Going On...');
h = ones(1, len_s)/len_s;
curve_sc = 10*log10(filter(h, 1, mse_sc));
curve_c  = 10*log10(filter(h, 1, mse_c));
noise_floor_dB = 10*log10(mean(p.^2)/1000);

%% ------------------------------- Figures -------------------------------
figure;
plot(curve_sc, 'r', 'LineWidth', 1.2); hold on;
leg = {'Split C-IAEFLN'};
if compare_with_ciaefln
    plot(curve_c, 'b', 'LineWidth', 1.2);
    leg{end+1} = 'C-IAEFLN (unsplit)';
end
plot([1 n_total], noise_floor_dB*[1 1], 'k--');
leg{end+1} = 'Noise floor';
xlabel('Iterations'); ylabel('MSE (dB)'); grid on;
legend(leg, 'Location', 'northeast');
title(sprintf('Case %d: Split C-IAEFLN, separate normalisation (%d trials)', ...
      case_no, no_of_trials));

figure;
plot(lam_sc, 'r', 'LineWidth', 1.2); hold on;
if compare_with_ciaefln
    plot(lam_c, 'b', 'LineWidth', 1.2);
end
grid on; ylim([0 1]);
xlabel('Iterations'); ylabel('\lambda(n)');
legend(leg(1:end-1), 'Location', 'best');
title('Mixing factor \lambda (mean over trials)');

it_h = (1:n_hist)*hist_step;
lg   = arrayfun(@(k) sprintf('i = %d', k), sel, 'UniformOutput', false);
figure;
subplot(2,1,1); plot(it_h, a_pos_h.', 'LineWidth', 1.1); grid on;
ylabel('a_{pos,i}'); title('Split C-IAEFLN: positive-side decay rates (last trial)');
legend(lg, 'Location', 'best');
subplot(2,1,2); plot(it_h, a_neg_h.', 'LineWidth', 1.1); grid on;
xlabel('Iterations'); ylabel('a_{neg,i}');
title('Split C-IAEFLN: negative-side decay rates (last trial)');

%% ---------------------------- Final results ----------------------------
fprintf('\nCase %d: average MSE of the last 1000 iterations\n', case_no);
if case_no == 1
    ends = [seg_len, 2*seg_len, 3*seg_len];
    fprintf('%-20s %9s %9s %9s\n', 'Filter', 'Part A', 'Part B', 'Part C');
    vs = arrayfun(@(t) 10*log10(mean(mse_sc(t-999:t))), ends);
    fprintf('%-20s %9.2f %9.2f %9.2f\n', 'Split C-IAEFLN', vs);
    if compare_with_ciaefln
        vc = arrayfun(@(t) 10*log10(mean(mse_c(t-999:t))), ends);
        fprintf('%-20s %9.2f %9.2f %9.2f\n', 'C-IAEFLN', vc);
    end
else
    fprintf('%-20s %9.2f dB   (final lambda %.3f)\n', 'Split C-IAEFLN', ...
            10*log10(mean(mse_sc(end-999:end))), lam_sc(end));
    if compare_with_ciaefln
        fprintf('%-20s %9.2f dB   (final lambda %.3f)\n', 'C-IAEFLN', ...
                10*log10(mean(mse_c(end-999:end))), lam_c(end));
    end
end
fprintf('Noise floor (last trial) = %.2f dB\n', noise_floor_dB);
fprintf('Split C-IAEFLN: %d weights + %d decay rates + 1 mixing parameter\n', ...
        M_L_split + M_NL_split, 2*M_f);
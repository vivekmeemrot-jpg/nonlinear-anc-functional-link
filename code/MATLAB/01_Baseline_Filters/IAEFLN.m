%IAEFLN
clc; clear; close all;

%  1 : Case I  - time-varying nonlinearity (eqs. 26-28), IAELMS
%  2 : Case II - nonlinearity with memory (eq. 29), IAENLMS
case_no = 2;

no_of_trials = 10;          % paper: 200 (Case I), 50 (Case II)
N      = 10;                % tap-delay length
a_init = 0;                 % initial decay parameters (paper Fig. 2)

switch case_no
    case 1
        B        = 2;
        seg_len  = 1e5;     % paper: 6e6 per part (18e6 total)
        n_total  = 3*seg_len;
        use_nlms = false;
        mu_w     = 0.01;    % paper, Case I
        mu_a     = 0.001;   % paper, Case I
        len_s    = 500;     % paper smoothing window, Case I
    case 2
        B        = 1;
        n_total  = 1e6;
        use_nlms = true;
        mu_w     = 8e-4;    % paper, Case II
        mu_a     = 5e-4;    % paper, Case II
        len_s    = 200;
    otherwise
        error('case_no must be 1 or 2');
end

% The paper does not give eta_w and eta_a (chosen "according to [12]").
% eta_a = 1e-3 lets the decay parameters drift; 0.1 is stable. With
% eta_a = 0.1 the IAEFLN converges faster if mu_a is raised to about 0.02.
eta_w = 1e-3;
eta_a = 0.1;

M_f = 2*B*N;                % number of decay parameters a_i
M   = (2*B + 1)*N + 1;      % number of weights
Bv  = (1:B)';

mse_acc = zeros(1, n_total);

% decay parameters to plot (paper Fig. 4: a_1, a_11, a_21, a_23, a_31)
sel = [1 11 21 23 31];
sel = sel(sel <= M_f);
hist_step = 100;
n_hist = floor(n_total/hist_step);

%% ---------------------------- Trials loop ------------------------------
for itr = 1:no_of_trials

    clc;
    fprintf('IAEFLN  Case %d  Independent Trial No: %d of %d\n', case_no, itr, no_of_trials);
    rng(itr);

    %% Input and unknown nonlinear system
    x = rand(1, n_total) - 0.5;              % uniform in [-0.5, 0.5]

    switch case_no
        case 1
            p  = zeros(1, n_total);
            iA = 1:seg_len;
            iB = seg_len+1:2*seg_len;
            iC = 2*seg_len+1:3*seg_len;

            % Part A, eq. (26): asymmetric loudspeaker nonlinearity
            xa = x(iA);
            r  = 1.5*xa - 0.3*xa.^2;
            th = 0.5*ones(size(r));  th(r > 0) = 4;
            p(iA) = 2*(1 ./ (1 + exp(-th.*r)) - 0.5);

            % Part B, eq. (27): symmetrical soft clipping, upsilon = 0.1
            v  = 0.1;
            xb = x(iB);  ab = abs(xb);
            pb = sign(xb);
            k1 = ab <= v;
            k2 = ab > v & ab <= 2*v;
            pb(k1) = (2/(3*v)) * xb(k1);
            pb(k2) = sign(xb(k2)) .* (3 - (2 - ab(k2)/v).^2) / 3;
            p(iB) = pb;

            % Part C, eq. (28)
            xc = x(iC);
            p(iC) = exp(xc/2) .* (sin(pi*xc) + 0.3*sin(3*pi*xc) + 0.1*sin(5*pi*xc));

        case 2
            % eq. (29)
            x4 = [zeros(1, 4), x(1:end-4)];
            p  = 0.6*sin(pi*x).^3 - 2 ./ (x.^3 + 2) - 0.1*cos(4*pi*x4) + 1.125;
    end

    d = awgn(p, 30, 'measured');             % 30 dB SNR

    %% Initialisation
    buf = zeros(1, N);
    M2  = zeros(2*B, N);
    w   = zeros(1, M);
    a   = a_init * ones(1, M_f);
    e2  = zeros(1, n_total);
    a_h = zeros(numel(sel), n_hist);
    hcnt = 0;

    for i = 1:n_total

        %% Tap-delay line
        buf = [x(i), buf(1:end-1)];

        %% Functional expansion, eq. (2)
        Arg = pi * Bv * buf;                 % B x N
        M2(1:2:end, :) = sin(Arg);
        M2(2:2:end, :) = cos(Arg);
        trig   = reshape(M2.', 1, []);       % [s1 c1 ... sB cB]
        absrep = repmat(abs(buf), 1, 2*B);   % |x(n-k)| for each term

        f  = exp(-a .* absrep) .* trig;      % independent decay rates
        gI = [1, buf, f];

        %% Output and error, eq. (3)
        e = d(i) - w * gI.';

        %% rho = chi .* gI .* w (expanded part only; first N+1 terms are 0)
        rho = -absrep .* f .* w(N+2:end);

        %% Updates
        if use_nlms
            w = w + mu_w * e * gI / (gI*gI.' + eta_w);     % eq. (13)
            a = a + (mu_a * e * rho) ./ (rho.^2 + eta_a);  % eq. (14)
        else
            w = w + mu_w * e * gI;                         % eq. (6)
            a = a + mu_a * e * rho;                        % eq. (10)
        end

        e2(i) = e^2;

        if mod(i, hist_step) == 0
            hcnt = hcnt + 1;
            a_h(:, hcnt) = a(sel).';
        end
    end

    mse_acc = mse_acc + e2 / no_of_trials;
end

%% ------------------------------ Smoothing ------------------------------
disp('Please Wait! Smoothing Operation is Going On...');
h = ones(1, len_s)/len_s;
mse_curve = 10*log10(filter(h, 1, mse_acc));

%% ------------------------------- Figures -------------------------------
figure;
plot(mse_curve, 'LineWidth', 1.2); grid on;
xlabel('Iterations'); ylabel('MSE (dB)');
title(sprintf('IAEFLN, Case %d (%d trials, %d-sample smoothing)', ...
      case_no, no_of_trials, len_s));

figure;
plot((1:n_hist)*hist_step, a_h.', 'LineWidth', 1.2); grid on;
xlabel('Iterations'); ylabel('a_i');
legend(arrayfun(@(k) sprintf('a_{%d}', k), sel, 'UniformOutput', false), ...
       'Location', 'best');
title('IAEFLN: individual decay parameters (last trial)');

%% ---------------------------- Final results ----------------------------
fprintf('\nIAEFLN, Case %d: average MSE of the last 1000 iterations\n', case_no);
if case_no == 1
    ends  = [seg_len, 2*seg_len, 3*seg_len];
    parts = {'Part A', 'Part B', 'Part C'};
    for k = 1:3
        fprintf('  %s : %8.2f dB\n', parts{k}, ...
                10*log10(mean(mse_acc(ends(k)-999:ends(k)))));
    end
else
    fprintf('  %8.2f dB\n', 10*log10(mean(mse_acc(end-999:end))));
end
fprintf('Weights = %d, decay parameters = %d\n', M, M_f);
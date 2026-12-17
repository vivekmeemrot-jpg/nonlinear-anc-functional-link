%% %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%%% LMS comparison of seven exponential functional link adaptive filters
%%%   1) AEFLN                          (Patel et al., TCAS-I 2016)
%%%   2) Split AEFLN                    (positive / negative input halves)
%%%   3) Collaborative AEFLN            (Patel, Pradhan, George, EUSIPCO 2017)
%%%   4) Split collaborative AEFLN
%%%   5) IAEFLN                         (Bhattacharjee, George, TCAS-II 2020)
%%%   6) Split IAEFLN
%%%   7) Split collaborative IAEFLN
%%%
%%% Task  : nonlinear system identification with a TIME-VARYING system.
%%%         The 100,000 samples are divided into four equal segments:
%%%           1) samples      1 - 25,000 : asymmetric sigmoid soft clipping
%%%                                        (loudspeaker model, eq. 26 of IAEFLN)
%%%           2) samples 25,001 - 50,000 : symmetric soft clipping, v = 0.1 (eq. 27)
%%%           3) samples 50,001 - 75,000 : exp(x/2)(sin(pi x)+0.3sin(3pi x)
%%%                                        +0.1 sin(5 pi x))           (eq. 28)
%%%           4) samples 75,001 - 100,000: nonlinearity with memory    (eq. 29)
%%%         The filters are NOT reset at the change points: they must re-adapt.
%%% Noise : awgn with 50 dB SNR, applied separately in each segment
%%%         (relative to that segment's measured output power)
%%% Update: LMS everywhere (no NLMS normalization)
%%%
%%% EQUAL NUMBER OF WEIGHTS (P = 1):
%%%   non-split filters : N = 10 -> 1 + 10 + 20        = 31 weights
%%%   split filters     : N = 5  -> 1 + 2*5 + 2*10     = 31 weights
%%% Decay parameters:
%%%   AEFLN 1, split AEFLN 2, collaborative 1, split collaborative 2,
%%%   IAEFLN 2PN = 20, split IAEFLN 2*2P*N/2 = 20, split collab IAEFLN 20
%%%
%%% ---------------------------------------------------------------------------
%%% AEFLN     : one decay rate a for all exp-trig terms
%%% IAEFLN    : one decay rate a_i per exp-trig term (vector of 2PN)
%%% SPLIT     : tap x > 0 -> positive half, x <= 0 -> negative half
%%%             (other half gets zeros). Each half has its own weights and
%%%             its own decay rate(s). Decay rates of split filters use a
%%%             small leak gamma_a.
%%% COLLAB.   : y = y_l + lambda*y_nl, lambda = 1/(1+exp(-alpha))
%%%             w_l learns from e = d - y, w_nl and decay rates learn from
%%%             e_nl = d - (y_l + y_nl); alpha learns from e (eq. 17, LMS).
%%%             Split collaborative: linear part [1, x+, x-], nonlinear part
%%%             split into positive / negative halves.
%% %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
clc;
clear all;
close all;

%% Experiment settings
no_of_independent_trials = 10;
no_of_inputs = 100000;
SNR_dB = 50;

%% Four segments (one nonlinearity each)
n_seg   = 4;
seg_len = no_of_inputs/n_seg;                 % 25,000 samples per segment
seg_idx = cell(1, n_seg);
for s = 1:n_seg
    seg_idx{s} = (s-1)*seg_len + 1 : s*seg_len;
end
seg_names = {'Sigmoid (asym.)', 'Soft clip (sym.)', 'Exp. harmonics', 'With memory'};

%% Filter sizes
P       = 1;              % expansion order
N_std   = 10;             % taps of non-split filters (must be even)
N_split = N_std/2;        % taps of split filters -> equal weights
K       = 2*P;            % exp-trig terms per tap

if mod(N_std, 2) ~= 0
    error('N_std must be even so that N_split = N_std/2 is an integer.');
end

M_std   = (2*P + 1)*N_std + 1;          % weights, non-split filters
M_half  = (2*P + 1)*N_split;            % weights per half, split AEFLN / IAEFLN
M_split = 2*M_half + 1;                 % weights, split filters

%% Step sizes (all LMS)
mu_w        = 0.005;   % all weights
mu_a_std    = 0.5;     % a: AEFLN, collaborative AEFLN
mu_a_split  = 0.1;     % a_pos, a_neg: split AEFLN, split collaborative AEFLN
mu_ai       = 0.1;     % a_i vectors: IAEFLN, split IAEFLN, split collab IAEFLN
gamma_a     = 3e-5;    % leak on decay rates of all split filters
mu_alpha    = 0.5;     % combination parameter alpha (collaborative filters)
alpha_max   = 4;       % alpha in [-4, 4] -> lambda in [0.018, 0.982]
alpha_init  = 0;       % lambda starts at 0.5

names = {'AEFLN', 'Split AEFLN', 'Collaborative AEFLN', 'Split collaborative AEFLN', ...
         'IAEFLN', 'Split IAEFLN', 'Split collaborative IAEFLN'};
n_f   = numel(names);
taps  = [N_std, N_split, N_std, N_split, N_std, N_split, N_split];
wts   = [M_std, M_split, M_std, M_split, M_std, M_split, M_split];
decay = [1, 2, 1, 2, K*N_std, 2*K*N_split, 2*K*N_split];

%% Storage
mse_acc = zeros(n_f, no_of_inputs);
lam_acc = zeros(3, no_of_inputs);     % lambda of the three collaborative filters

%% Monte Carlo simulation
for itr = 1:no_of_independent_trials

    clc;
    disp(['Independent Trial No: ', num2str(itr), ' of ', num2str(no_of_independent_trials)])
    rng(itr);

    %% Input
    input = rand(1, no_of_inputs) - 0.5;

    %% Unknown time-varying system: four nonlinearities, one per segment
    p = zeros(1, no_of_inputs);

    % Segment 1: asymmetric sigmoid soft clipping (loudspeaker model)
    x1  = input(seg_idx{1});
    q   = 1.5*x1 - 0.3*x1.^2;
    rho = 0.5*ones(size(q));  rho(q > 0) = 4;
    p(seg_idx{1}) = 2*((1 ./ (1 + exp(-rho.*q))) - 0.5);

    % Segment 2: symmetric soft clipping with upsilon = 0.1
    v  = 0.1;
    x2 = input(seg_idx{2});  ab = abs(x2);
    p2 = sign(x2);                                   % |x| > 2v : saturated at +-1
    k1 = ab <= v;                                    % linear region
    k2 = ab > v & ab <= 2*v;                         % soft transition
    p2(k1) = (2/(3*v)) * x2(k1);
    p2(k2) = sign(x2(k2)) .* (3 - (2 - ab(k2)/v).^2) / 3;
    p(seg_idx{2}) = p2;

    % Segment 3: exponentially weighted sum of odd harmonics
    x3 = input(seg_idx{3});
    p(seg_idx{3}) = exp(x3/2) .* (sin(pi*x3) + 0.3*sin(3*pi*x3) + 0.1*sin(5*pi*x3));

    % Segment 4: nonlinearity with memory, uses x(n) and x(n-4)
    x_d4 = [zeros(1, 4), input(1:end-4)];            % x(n-4)
    p4   = 0.6*sin(pi*input).^3 - 2 ./ (input.^3 + 2) - 0.1*cos(4*pi*x_d4) + 1.125;
    p(seg_idx{4}) = p4(seg_idx{4});

    %% 50 dB SNR noise, measured separately for each segment
    d_all = zeros(1, no_of_inputs);
    for s = 1:n_seg
        d_all(seg_idx{s}) = awgn(p(seg_idx{s}), SNR_dB, 'measured');
    end

    %% ---------------- Initialisation ----------------
    % 1) AEFLN
    w1 = zeros(1, M_std);  a1 = 0;
    % 2) Split AEFLN
    w0_2 = 0;  wp2 = zeros(1, M_half);  wn2 = zeros(1, M_half);  ap2 = 0;  an2 = 0;
    % 3) Collaborative AEFLN
    wl3 = zeros(1, N_std + 1);  wnl3 = zeros(1, K*N_std);  a3 = 0;  al3 = alpha_init;
    % 4) Split collaborative AEFLN
    wl4 = zeros(1, 2*N_split + 1);  wnp4 = zeros(1, K*N_split);  wnn4 = zeros(1, K*N_split);
    ap4 = 0;  an4 = 0;  al4 = alpha_init;
    % 5) IAEFLN
    w5 = zeros(1, M_std);  a5 = zeros(1, K*N_std);
    % 6) Split IAEFLN
    w0_6 = 0;  wp6 = zeros(1, M_half);  wn6 = zeros(1, M_half);
    ap6 = zeros(1, K*N_split);  an6 = zeros(1, K*N_split);
    % 7) Split collaborative IAEFLN
    wl7 = zeros(1, 2*N_split + 1);  wnp7 = zeros(1, K*N_split);  wnn7 = zeros(1, K*N_split);
    ap7 = zeros(1, K*N_split);  an7 = zeros(1, K*N_split);  al7 = alpha_init;

    buf_std   = zeros(1, N_std);
    buf_split = zeros(1, N_split);
    e2  = zeros(n_f, no_of_inputs);
    lam = zeros(3, no_of_inputs);

    for i = 1:no_of_inputs

        d = d_all(i);

        %% Tap-delay lines
        buf_std   = [input(i) buf_std(1:end-1)];
        buf_split = [input(i) buf_split(1:end-1)];

        %% Common pieces: non-split filters (N_std taps)
        X = buf_std;
        trig = [];
        for l = 1:P
            trig = [trig, sin(pi*l*X), cos(pi*l*X)];   % [sin(1) cos(1) ... sin(P) cos(P)]
        end
        aXr = repmat(abs(X), 1, K);                    % |x| for every exp-trig term

        %% Common pieces: split filters (N_split taps)
        Y = buf_split;
        trig_s = [];
        for l = 1:P
            trig_s = [trig_s, sin(pi*l*Y), cos(pi*l*Y)];
        end
        aYr   = repmat(abs(Y), 1, K);
        m_pos = double(Y >  0);   m_neg = double(Y <= 0);
        mp_r  = repmat(m_pos, 1, K);   mn_r = repmat(m_neg, 1, K);
        xl_split = [1, Y.*m_pos, Y.*m_neg];            % piecewise-linear part

        %% ================= 1) AEFLN =================
        f1 = exp(-a1*aXr).*trig;
        u1 = [1, X, f1];
        e  = d - w1*u1';
        a1 = a1 + mu_a_std*e*((-aXr.*f1)*w1(N_std+2:end)');
        w1 = w1 + mu_w*e*u1;
        e2(1, i) = e^2;

        %% ================= 2) Split AEFLN =================
        fp = exp(-ap2*aYr).*trig_s.*mp_r;
        fn = exp(-an2*aYr).*trig_s.*mn_r;
        up = [Y.*m_pos, fp];   un = [Y.*m_neg, fn];
        e  = d - (w0_2 + wp2*up' + wn2*un');
        gp = (-aYr.*fp)*wp2(N_split+1:end)';
        gn = (-aYr.*fn)*wn2(N_split+1:end)';
        ap2 = (1 - gamma_a)*ap2 + mu_a_split*e*gp;
        an2 = (1 - gamma_a)*an2 + mu_a_split*e*gn;
        w0_2 = w0_2 + mu_w*e;
        wp2  = wp2  + mu_w*e*up;
        wn2  = wn2  + mu_w*e*un;
        e2(2, i) = e^2;

        %% ================= 3) Collaborative AEFLN =================
        xl  = [1, X];
        xnl = exp(-a3*aXr).*trig;
        yl  = wl3*xl';   ynl = wnl3*xnl';
        lm  = 1/(1 + exp(-al3));
        e   = d - (yl + lm*ynl);                 % overall error
        enl = d - (yl + ynl);                    % local error, nonlinear part
        g   = (-aXr.*xnl)*wnl3';
        wl3  = wl3  + mu_w*e*xl;
        wnl3 = wnl3 + mu_w*enl*xnl;
        a3   = a3   + mu_a_std*enl*g;
        al3  = min(max(al3 + mu_alpha*e*ynl*lm*(1 - lm), -alpha_max), alpha_max);
        e2(3, i) = e^2;   lam(1, i) = lm;

        %% ================= 4) Split collaborative AEFLN =================
        xp  = exp(-ap4*aYr).*trig_s.*mp_r;
        xn  = exp(-an4*aYr).*trig_s.*mn_r;
        yl  = wl4*xl_split';   ynl = wnp4*xp' + wnn4*xn';
        lm  = 1/(1 + exp(-al4));
        e   = d - (yl + lm*ynl);
        enl = d - (yl + ynl);
        gp  = (-aYr.*xp)*wnp4';   gn = (-aYr.*xn)*wnn4';
        wl4  = wl4  + mu_w*e*xl_split;
        wnp4 = wnp4 + mu_w*enl*xp;
        wnn4 = wnn4 + mu_w*enl*xn;
        ap4  = (1 - gamma_a)*ap4 + mu_a_split*enl*gp;
        an4  = (1 - gamma_a)*an4 + mu_a_split*enl*gn;
        al4  = min(max(al4 + mu_alpha*e*ynl*lm*(1 - lm), -alpha_max), alpha_max);
        e2(4, i) = e^2;   lam(2, i) = lm;

        %% ================= 5) IAEFLN =================
        f5 = exp(-a5.*aXr).*trig;                % one decay rate per term
        u5 = [1, X, f5];
        e  = d - w5*u5';
        a5 = a5 + mu_ai*e*(-aXr.*f5.*w5(N_std+2:end));   % element-wise gradient
        w5 = w5 + mu_w*e*u5;
        e2(5, i) = e^2;

        %% ================= 6) Split IAEFLN =================
        fp = exp(-ap6.*aYr).*trig_s.*mp_r;
        fn = exp(-an6.*aYr).*trig_s.*mn_r;
        up = [Y.*m_pos, fp];   un = [Y.*m_neg, fn];
        e  = d - (w0_6 + wp6*up' + wn6*un');
        ap6 = (1 - gamma_a)*ap6 + mu_ai*e*(-aYr.*fp.*wp6(N_split+1:end));
        an6 = (1 - gamma_a)*an6 + mu_ai*e*(-aYr.*fn.*wn6(N_split+1:end));
        w0_6 = w0_6 + mu_w*e;
        wp6  = wp6  + mu_w*e*up;
        wn6  = wn6  + mu_w*e*un;
        e2(6, i) = e^2;

        %% ================= 7) Split collaborative IAEFLN =================
        xp  = exp(-ap7.*aYr).*trig_s.*mp_r;
        xn  = exp(-an7.*aYr).*trig_s.*mn_r;
        yl  = wl7*xl_split';   ynl = wnp7*xp' + wnn7*xn';
        lm  = 1/(1 + exp(-al7));
        e   = d - (yl + lm*ynl);
        enl = d - (yl + ynl);
        ap7 = (1 - gamma_a)*ap7 + mu_ai*enl*(-aYr.*xp.*wnp7);
        an7 = (1 - gamma_a)*an7 + mu_ai*enl*(-aYr.*xn.*wnn7);
        wl7  = wl7  + mu_w*e*xl_split;
        wnp7 = wnp7 + mu_w*enl*xp;
        wnn7 = wnn7 + mu_w*enl*xn;
        al7  = min(max(al7 + mu_alpha*e*ynl*lm*(1 - lm), -alpha_max), alpha_max);
        e2(7, i) = e^2;   lam(3, i) = lm;
    end

    mse_acc = mse_acc + e2  / no_of_independent_trials;
    lam_acc = lam_acc + lam / no_of_independent_trials;
end

%% Smoothing (moving average of length 200)
disp('Please Wait! Smoothing Operation is Going On...')
L = 200;
h = (1/L)*ones(1, L);
curves = zeros(n_f, no_of_inputs);
for f = 1:n_f
    curves(f, :) = 10*log10(filter(h, 1, mse_acc(f, :)));
end

%% Figure 1: learning curves
colors = [0 0 1; 1 0 0; 0 0 0; 1 0 1; 0 0.6 0; 1 0.5 0; 0 0.7 0.7];
figure;
for f = 1:n_f
    plot(curves(f, :), 'Color', colors(f, :), 'LineWidth', 1); hold on;
end
for s = 1:n_seg-1
    xline(s*seg_len, 'k:', 'HandleVisibility', 'off');   % system change points
end
xlabel('Iterations'); ylabel('MSE (dB)'); grid on;
leg = arrayfun(@(f) sprintf('%s (N = %d, %d weights)', names{f}, taps(f), wts(f)), ...
               1:n_f, 'UniformOutput', false);
legend(leg, 'Location', 'northeast');
title(sprintf('Time-varying system (4 nonlinearities), LMS, %d dB SNR', SNR_dB));

%% Figure 2: combination parameter of the collaborative filters
figure;
plot(lam_acc(1, :), 'k', 'LineWidth', 1); hold on;
plot(lam_acc(2, :), 'm', 'LineWidth', 1);
plot(lam_acc(3, :), 'Color', [0 0.7 0.7], 'LineWidth', 1);
for s = 1:n_seg-1
    xline(s*seg_len, 'k:', 'HandleVisibility', 'off');
end
xlabel('Iterations'); ylabel('\lambda(n)'); grid on; ylim([0 1.05]);
legend('Collaborative AEFLN', 'Split collaborative AEFLN', 'Split collaborative IAEFLN', ...
       'Location', 'southeast');
title('Combination parameter (mean over trials)');

%% MSE over the last 1000 iterations of each segment
fprintf('\nTime-varying system, LMS, %d dB SNR, P = %d, %d trials\n', SNR_dB, P, no_of_independent_trials);
fprintf('Average MSE (dB) over the last 1000 iterations of each segment\n');
fprintf('%-28s %5s %8s %7s', 'Filter', 'Taps', 'Weights', 'Decay');
for s = 1:n_seg
    fprintf(' %17s', seg_names{s});
end
fprintf('\n');
for f = 1:n_f
    fprintf('%-28s %5d %8d %7d', names{f}, taps(f), wts(f), decay(f));
    for s = 1:n_seg
        t_end = s*seg_len;
        fprintf(' %17.2f', 10*log10(mean(mse_acc(f, t_end-999:t_end))));
    end
    fprintf('\n');
end
fprintf('\nFinal lambda: collab AEFLN = %.4f, split collab AEFLN = %.4f, split collab IAEFLN = %.4f\n', ...
        lam_acc(1, end), lam_acc(2, end), lam_acc(3, end));

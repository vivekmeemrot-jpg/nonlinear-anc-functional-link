%% ========================================================================
%  Split Functional Link Adaptive Filter (SFLAF) and
%  Collaborative FLAF (CFLAF) for nonlinear system identification
%
%  Following the split structure of:
%  D. Comminiello, M. Scarpiniti, L. A. Azpicueta-Ruiz, J. Arenas-Garcia,
%  A. Uncini, "Functional link adaptive filters for nonlinear acoustic echo
%  cancellation," IEEE Trans. Audio, Speech, Lang. Process., 2013.
%
%  Four filters are run on exactly the same data:
%    1) Linear NLMS          y = wL' xL
%    2) Standard FLAF        one weight vector on [xL, g], one NLMS update
%    3) Split FLAF (SFLAF)   y = yL + yFL, separate NLMS for each branch
%    4) Collaborative FLAF   y = yL + lambda*yFL, lambda in (0,1) adapted
%                            so the nonlinear branch is used only if it helps
%
%  xL = [1, x(n), ..., x(n-N+1)]                      (linear branch input)
%  g  = [sin(pi l x(n-k)), cos(pi l x(n-k))],          (nonlinear branch input)
%        l = 1..P, k = 0..Ne-1
%
%  Requires awgn (Communications Toolbox).
%% ========================================================================
clc; clear; close all;

%% ------------------------- Choose the system ----------------------------
%  'sigmoid' : soft-clipping loudspeaker model (memoryless, asymmetric)
%  'case2'   : Case-II system with memory (sin^3, rational, delayed cos)
%  'linear'  : purely linear FIR system (shows CFLAF switching off)
system_type = 'sigmoid';

%% ----------------------------- Parameters ------------------------------
no_of_independent_trials = 10;
no_of_inputs = 100000;

N  = 10;        % taps in the linear branch
Ne = 10;        % taps expanded in the nonlinear branch (can be < N)
P  = 2;         % trigonometric expansion order

mu_lin   = 0.2;     % linear NLMS
mu_joint = 0.2;     % standard (joint) FLAF
mu_L     = 0.2;     % SFLAF / CFLAF linear branch
mu_FL    = 0.1;     % SFLAF / CFLAF nonlinear branch
delta    = 1e-2;    % NLMS regularisation

mu_a     = 0.5;     % CFLAF mixing-parameter step size
beta     = 0.9;     % forgetting factor for the power of yFL
eps_r    = 1e-3;    % regularisation of that power
a_max    = 4;       % |a| <= 4 keeps lambda in [0.018, 0.982] so it can
                    % always move back (a saturated sigmoid stops learning)

Lh   = (1:P)';
M_L  = N + 1;           % bias + N linear taps
M_FL = 2*P*Ne;          % sin + cos terms

% Fixed impulse response for the 'linear' system (same in every trial)
rng(100);
h_lin = randn(1, N) .* exp(-0.5*(0:N-1));
h_lin = h_lin / norm(h_lin);

%% ------------------------------ Storage --------------------------------
err_lin   = zeros(no_of_independent_trials, no_of_inputs);
err_joint = zeros(no_of_independent_trials, no_of_inputs);
err_sflaf = zeros(no_of_independent_trials, no_of_inputs);
err_cflaf = zeros(no_of_independent_trials, no_of_inputs);
lam_all   = zeros(no_of_independent_trials, no_of_inputs);

%% ---------------------------- Trials loop ------------------------------
for itr = 1:no_of_independent_trials

    clc;
    fprintf('Independent Trial No: %d of %d   (system: %s)\n', ...
            itr, no_of_independent_trials, system_type);
    rng(itr);

    %% Input, noise and unknown system (shared by all four filters)
    input = rand(1, no_of_inputs) - 0.5;
    noise = awgn(input, 30) - input;        % noise power 1e-3 -> -30 dB

    switch system_type
        case 'sigmoid'
            q   = 1.5*input - 0.3*input.^2;
            rho = 0.5*ones(size(q));
            rho(q > 0) = 4;
            d_clean = 2*((1 ./ (1 + exp(-rho.*q))) - 0.5);
        case 'case2'
            x3 = [zeros(1, 3), input(1:end-3)];          % x(n-3)
            d_clean = 0.6*sin(pi*input).^3 - 2 ./ (input.^3 + 2) ...
                      - 0.1*cos(4*pi*x3) + 1.125;
        case 'linear'
            d_clean = filter(h_lin, 1, input);
        otherwise
            error('Unknown system_type');
    end
    desired = d_clean + noise;

    %% Initialisation
    buf = zeros(1, N);

    w_lin   = zeros(1, M_L);            % 1) linear NLMS
    w_joint = zeros(1, M_L + M_FL);     % 2) standard FLAF
    wL_s    = zeros(1, M_L);            % 3) SFLAF linear branch
    wFL_s   = zeros(1, M_FL);           %    SFLAF nonlinear branch
    wL_c    = zeros(1, M_L);            % 4) CFLAF linear branch
    wFL_c   = zeros(1, M_FL);           %    CFLAF nonlinear branch
    a       = 0;                        %    lambda = 0.5 at start
    r       = 0;                        %    power estimate of yFL

    e_lin   = zeros(1, no_of_inputs);
    e_joint = zeros(1, no_of_inputs);
    e_sflaf = zeros(1, no_of_inputs);
    e_cflaf = zeros(1, no_of_inputs);
    lam_h   = zeros(1, no_of_inputs);

    for i = 1:no_of_inputs

        %% Inputs of the two branches
        buf = [input(i), buf(1:end-1)];
        xL  = [1, buf];                                   % linear branch
        A   = pi * Lh * buf(1:Ne);                        % P x Ne
        g   = [reshape(sin(A), 1, []), reshape(cos(A), 1, [])];  % FL branch
        d   = desired(i);

        nL = delta + xL*xL.';          % energies for normalisation
        nG = delta + g*g.';

        %% 1) Linear NLMS
        e = d - w_lin*xL.';
        w_lin = w_lin + mu_lin*e*xL/nL;
        e_lin(i) = e;

        %% 2) Standard FLAF: one vector, one step size, one normalisation
        phi = [xL, g];
        e = d - w_joint*phi.';
        w_joint = w_joint + mu_joint*e*phi/(delta + phi*phi.');
        e_joint(i) = e;

        %% 3) Split FLAF: two branches, shared error, separate NLMS
        yL  = wL_s*xL.';
        yFL = wFL_s*g.';
        e   = d - (yL + yFL);
        wL_s  = wL_s  + mu_L *e*xL/nL;     % normalised by linear energy only
        wFL_s = wFL_s + mu_FL*e*g /nG;     % normalised by FL energy only
        e_sflaf(i) = e;

        %% 4) Collaborative FLAF: y = yL + lambda*yFL
        lam = 1/(1 + exp(-a));
        yL  = wL_c*xL.';
        yFL = wFL_c*g.';
        e   = d - (yL + lam*yFL);          % overall error (filter output)
        eFL = d - (yL + yFL);              % error of the full nonlinear filter

        % linear branch: overall error; nonlinear branch: its own error, so
        % it keeps learning even while lambda is small
        wL_c  = wL_c  + mu_L *e  *xL/nL;
        wFL_c = wFL_c + mu_FL*eFL*g /nG;

        % mixing parameter: normalised gradient descent on e^2
        %   d y / d a = yFL * lambda * (1 - lambda)
        r = beta*r + (1 - beta)*yFL^2;
        a = a + (mu_a/(r + eps_r)) * e * yFL * lam*(1 - lam);
        a = min(max(a, -a_max), a_max);

        e_cflaf(i) = e;
        lam_h(i)   = lam;
    end

    err_lin(itr, :)   = e_lin.^2;
    err_joint(itr, :) = e_joint.^2;
    err_sflaf(itr, :) = e_sflaf.^2;
    err_cflaf(itr, :) = e_cflaf.^2;
    lam_all(itr, :)   = lam_h;
end

%% ------------------------------ Smoothing ------------------------------
disp('Please Wait! Smoothing Operation is Going On...');
len_s = 200;
h = ones(1, len_s)/len_s;
sm = @(E) 10*log10(filter(h, 1, mean(E, 1)));   % average, then smooth

curve_lin   = sm(err_lin);
curve_joint = sm(err_joint);
curve_sflaf = sm(err_sflaf);
curve_cflaf = sm(err_cflaf);

noise_floor_dB = -30;   % awgn(x,30) assumes signal power 1 -> noise 1e-3

%% ------------------------------- Figures -------------------------------
figure;
plot(curve_lin,   'LineWidth', 1.1); hold on;
plot(curve_joint, 'LineWidth', 1.1);
plot(curve_sflaf, 'LineWidth', 1.1);
plot(curve_cflaf, 'LineWidth', 1.1);
plot([1 no_of_inputs], noise_floor_dB*[1 1], 'k--');
xlabel('Iterations'); ylabel('MSE (dB)'); grid on;
legend('Linear NLMS', 'Standard FLAF', 'Split FLAF', 'Collaborative FLAF', ...
       'Noise floor', 'Location', 'northeast');
title(sprintf('Learning curves (%s, N = %d, N_e = %d, P = %d)', system_type, N, Ne, P));

figure;
plot(mean(lam_all, 1), 'LineWidth', 1.2);
xlabel('Iterations'); ylabel('\lambda(n)'); grid on; ylim([0 1]);
title('CFLAF mixing factor (mean over trials): 1 = nonlinear branch on, 0 = off');

%% ---------------------------- Printed table ----------------------------
last = @(E) 10*log10(mean(mean(E(:, end-999:end))));
fprintf('\nSystem: %s   (noise floor %.1f dB)\n', system_type, noise_floor_dB);
fprintf('-------------------------------------------------------------\n');
fprintf('%-22s %10s %22s\n', 'Filter', 'Weights', 'MSE last 1000 (dB)');
fprintf('-------------------------------------------------------------\n');
fprintf('%-22s %10d %22.2f\n', 'Linear NLMS',        M_L,            last(err_lin));
fprintf('%-22s %10d %22.2f\n', 'Standard FLAF',      M_L + M_FL,     last(err_joint));
fprintf('%-22s %10d %22.2f\n', 'Split FLAF',         M_L + M_FL,     last(err_sflaf));
fprintf('%-22s %10d %22.2f\n', 'Collaborative FLAF', M_L + M_FL + 1, last(err_cflaf));
fprintf('-------------------------------------------------------------\n');
fprintf('Final lambda (mean over trials) = %.3f\n', mean(lam_all(:, end)));
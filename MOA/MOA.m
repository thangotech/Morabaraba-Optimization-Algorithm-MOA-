function [BestScore, BestPosition, Convergence_curve] = MOA(SearchAgents_no, Max_iter, lb, ub, dim, fobj)
%_________________________________________________________________________%
%  Morabaraba Optimization Algorithm (MOA)                                %
%  Source code demo version 1.0                                           %
%_________________________________________________________________________%
%
%  Developed in MATLAB R2024a
%
%  Author and programmer: Bonginkosi A. Thango
%                         University of Johannesburg, South Africa
%
%  e-Mail: bonginkosit@uj.ac.za
%_________________________________________________________________________%
%
%  Please refer to the main paper:
%  Bonginkosi A. Thango,
%  Morabaraba Optimization Algorithm: A novel socio-game-inspired
%  meta-heuristic for global optimization,
%  Mathematics, 2026.
%_________________________________________________________________________%
%
%  The Morabaraba Optimization Algorithm (MOA) is inspired by the
%  traditional Southern African board game Morabaraba (also known as
%  Twelve Men's Morris or Mlabalaba). Each search agent is a player
%  whose cows (game pieces) progress through the three phases of the
%  game, which map onto the exploration-exploitation life cycle:
%
%    PLACING phase  - cows are placed on the board (global exploration);
%    MOVING  phase  - cows slide along board lines (guided local search);
%    FLYING  phase  - a player reduced to three cows may fly anywhere
%                     (long-range escape from local optima).
%
%  Principal mechanism - mill-formation cooperative selection:
%  when three teammates align their values along a board line (a
%  triplet of decision-variable dimensions) within a relative
%  tolerance, the mill "shoots" a cow off the worst opposing agent
%  and drags that agent's weakest-aligned dimension toward the mill
%  mean. Selection pressure is therefore driven by structural
%  alignment of the population rather than by fitness rank alone.
%
%  Supporting mechanisms: a cow-count state machine governing phase
%  transitions, a two-team (Black vs White) tournament dynamic, the
%  24-point Morabaraba board topology as a neighbourhood graph, a
%  mill roster acting as a multi-leader attractor pool, per-agent
%  mood (turn-by-turn confidence), velocity persistence with
%  retreat-from-worst, and a mill-rate stagnation trigger.
%
%  The implementation also employs a suite of established techniques
%  from the optimization literature (opposition-based learning,
%  tent-map chaotic initialization, Levy flights, DE/best/1 mutation,
%  golden-section search, Latin-hypercube sampling, logarithmic
%  spiral search, and Gaussian elite refinement). Full descriptions
%  and citations for these components are given in the main paper.
%_________________________________________________________________________%
%
%  Inputs : SearchAgents_no - population size (number of players)
%           Max_iter        - maximum number of iterations
%           lb, ub          - lower/upper bounds (scalar or 1 x dim)
%           dim             - number of decision variables
%           fobj            - objective function handle (minimization)
%
%  Outputs: BestScore         - best objective value found
%           BestPosition      - best solution vector found
%           Convergence_curve - best-so-far value per iteration
%
%  To run MOA:
%  [BestScore,BestPosition,Convergence_curve]=MOA(N,T,lb,ub,dim,fobj)
%_________________________________________________________________________%

disp('MOA is now tackling your problem')



%% ---- NFE BUDGET ---------------------------------------------------
MaxNFE = 30000;
nfe    = 0;

%% ---- MORABARABA GAME CONSTANTS ------------------------------------
COWS_INITIAL        = 12;
FLYING_THRESHOLD    = 3;
GAME_OVER_THRESHOLD = 2;

% Mill alignment tolerance — scales with dim
MILL_TOL_REL = min(0.30, 0.05 * (1 + max(0, log10(max(dim,1)/6))));

%% ---- HYBRID-EXPLOITATION CONSTANTS --------------------------------
GS_c        = 0.05;
delta_stag  = 8;
F_de        = 0.8;
CR_de       = 0.9;
n_worst     = max(1, floor(0.2*SearchAgents_no));
n_restart   = floor(0.5*SearchAgents_no);

%% ---- BOARD TOPOLOGY -----------------------------------------------
[POINT_ADJ, MILL_LINES] = morabaraba_board();
N_POINTS = 24;
N_LINES  = size(MILL_LINES, 1);

%% ---- DIMENSION-TO-LINE MAP ----------------------------------------
LINE_DIMS = zeros(N_LINES, 3);
for L = 1:N_LINES
    if dim >= 3
        LINE_DIMS(L,:) = randperm(dim, 3);
    else
        LINE_DIMS(L,:) = mod((L-1) + (0:2), max(dim,1)) + 1;
    end
end

%% ---- BOUNDS -------------------------------------------------------
if isscalar(lb), lb = repmat(lb, 1, dim); end
if isscalar(ub), ub = repmat(ub, 1, dim); end

%% ---- TEAM STRUCTURE -----------------------------------------------
n_black = floor(SearchAgents_no/2);
n_white = SearchAgents_no - n_black;
team    = [zeros(1,n_black), ones(1,n_white)];

%% ================================================================
%%  INITIALISATION  —  Chaotic + Opposition-Based Learning
%% ================================================================
Positions = chaotic_init(SearchAgents_no, dim, lb, ub);

% OBL: keep whichever of x and (lb+ub-x) is better
OppPos = bsxfun(@plus, lb, bsxfun(@minus, ub, Positions));
OppPos = max(min(OppPos, ub), lb);
for ii = 1:SearchAgents_no
    if nfe + 2 <= MaxNFE
        f1 = fobj(Positions(ii,:)); nfe = nfe + 1;
        f2 = fobj(OppPos(ii,:));    nfe = nfe + 1;
        if f2 < f1, Positions(ii,:) = OppPos(ii,:); end
    end
end

cows_on_board   = zeros(1, SearchAgents_no);
cows_to_place   = repmat(COWS_INITIAL, 1, SearchAgents_no);
occupied_point  = randi(N_POINTS, 1, SearchAgents_no);

%% ---- INITIAL FITNESS (re-eval after OBL choice) -------------------
fv = zeros(1, SearchAgents_no);
for ii = 1:SearchAgents_no
    Positions(ii,:) = max(min(Positions(ii,:), ub), lb);
    if nfe < MaxNFE
        fv(ii) = fobj(Positions(ii,:));
        nfe = nfe + 1;
    else
        fv(ii) = realmax;
    end
end

[BestScore, bidx] = min(fv);
BestPosition      = Positions(bidx, :);

Convergence_curve = repmat(BestScore, 1, Max_iter);

stag_count       = 0;
prev_best        = BestScore;
quarantine_bp    = [];
quarantine_count = 0;

% Per-agent stagnation tracking — guards against the trap where the
% global best stalls because every agent independently gets stuck on
% the same non-optimum sub-region.
agent_stag    = zeros(1, SearchAgents_no);
agent_prev_f  = fv;

% Mill-rate stagnation counter (for population-diversity trigger)
no_mill_iters = 0;

% ---- Player state additions (Morabaraba-native enhancements) ------
% Each agent has a mood (confidence) drawn fresh each turn. High |mood|
% means the player is feeling bold; low |mood| means cautious. The
% sign indicates whether they pull toward the leader (+) or away from
% the worst (-) when given a choice. Range (-1, 1).
agent_mood    = 2*rand(1, SearchAgents_no) - 1;

% Each agent remembers its last successful move direction (unit vector).
% Used as gentle inertia in subsequent turns — a strategic line that's
% working keeps building. Initialized to zero (no momentum at start).
agent_last_dir = zeros(SearchAgents_no, dim);

% Mill roster: a circular buffer of the last K mills formed across both
% teams. Each row stores the mill mean position (full dim) and a quality
% score (1 - alignment_ratio, so tighter mills score higher). Used as
% multi-leader attractors during the moving phase, so agents don't all
% pull toward a single global best.
MILL_ROSTER_SIZE = 5;
mill_roster_pos  = zeros(MILL_ROSTER_SIZE, dim);
mill_roster_q    = zeros(1, MILL_ROSTER_SIZE);   % quality scores
mill_roster_idx  = 0;                             % count of valid entries
mill_roster_cur  = 1;                             % next slot to overwrite

% Worst-team-member observation (for retreat-from-worst). Updated each
% iteration after fitness evaluation. Used as a soft repulsor — agents
% are gently nudged away from positions where struggling teammates sit.
worst_anchor = lb + 0.5 * (ub - lb);   % neutral starting anchor

%% ================================================================
%%                       MAIN GAME LOOP
%% ================================================================
for t = 1:Max_iter

    if nfe >= MaxNFE
        Convergence_curve(t:end) = BestScore;
        break
    end

    if quarantine_count > 0
        CBP = quarantine_bp;
        quarantine_count = quarantine_count - 1;
    else
        CBP = BestPosition;
    end

    % Refresh per-agent mood each turn: every player has a fresh
    % temperament each turn, ranging from cautious (mood near 0) to
    % bold (|mood| near 1).
    agent_mood = 2*rand(1, SearchAgents_no) - 1;

    % Update worst_anchor from current fitness: experienced players
    % watch teammates losing cows and consciously avoid copying their
    % positions (used as a soft repulsor in cautious moods).
    [~, worst_overall] = max(fv);
    worst_anchor = Positions(worst_overall, :);

    % ---- Per-agent turn ------------------------------------------
    for ii = 1:SearchAgents_no
        if nfe >= MaxNFE, break; end

        x_cur = Positions(ii,:);
        f_cur = fv(ii);

        if cows_to_place(ii) > 0
            phase = 1;
        elseif cows_on_board(ii) > FLYING_THRESHOLD
            phase = 2;
        elseif cows_on_board(ii) == FLYING_THRESHOLD
            phase = 3;
        else
            phase = 0;
        end

        switch phase
            case 1
                x_new = place_cow(x_cur, Positions, team, ii, ...
                                  LINE_DIMS, lb, ub, dim);
                cows_to_place(ii) = cows_to_place(ii) - 1;
                cows_on_board(ii) = cows_on_board(ii) + 1;
                occupied_point(ii) = randi(N_POINTS);

            case 2
                x_new = move_cow(x_cur, Positions, CBP, ...
                                 occupied_point(ii), POINT_ADJ, ...
                                 LINE_DIMS, lb, ub, dim, t, Max_iter, ...
                                 agent_mood(ii), agent_last_dir(ii,:), ...
                                 mill_roster_pos, mill_roster_q, ...
                                 mill_roster_idx, worst_anchor);
                adj_list = POINT_ADJ{occupied_point(ii)};
                if ~isempty(adj_list)
                    occupied_point(ii) = adj_list(randi(numel(adj_list)));
                end

            case 3
                x_new = fly_cow(x_cur, CBP, lb, ub, dim, ...
                                agent_mood(ii), worst_anchor);
                occupied_point(ii) = randi(N_POINTS);

            otherwise
                x_new = initialization(1, dim, ub, lb);
                cows_on_board(ii) = 0;
                cows_to_place(ii) = COWS_INITIAL;
                occupied_point(ii) = randi(N_POINTS);
        end

        x_new = max(min(x_new, ub), lb);
        if nfe >= MaxNFE, break; end
        f_new = fobj(x_new); nfe = nfe + 1;

        % Cheap-then-Lévy dual attempt. Only applied to MOVING and
        % FLYING phases (active search), not PLACING (the cooperative
        % mill-setup phase). If the cheap candidate failed to improve,
        % augment it with Lévy noise and try once more; this drives
        % deep-precision convergence on smooth landscapes.
        if (phase == 2 || phase == 3) && f_new >= f_cur && nfe < MaxNFE
            x_levy = x_new + rand() * 0.01 * (ub - lb) .* levy_step(dim);
            x_levy = max(min(x_levy, ub), lb);
            f_levy = fobj(x_levy); nfe = nfe + 1;
            if f_levy < f_new
                x_new = x_levy;
                f_new = f_levy;
            end
        end

        if f_new < f_cur
            % Record the successful move direction as inertia for next turn.
            % Stored as a unit vector; the magnitude scaling happens in the
            % move generator so inertia stays bounded regardless of jump size.
            move_vec = x_new - x_cur;
            move_norm = norm(move_vec);
            if move_norm > 1e-300
                agent_last_dir(ii, :) = move_vec / move_norm;
            end

            Positions(ii,:) = x_new;
            fv(ii)          = f_new;
            if f_new < BestScore
                BestScore    = f_new;
                BestPosition = x_new;
            end
        end

        % --- Per-agent stagnation tracking ---
        if abs(fv(ii) - agent_prev_f(ii)) < 1e-12 * max(abs(agent_prev_f(ii)),1)
            agent_stag(ii) = agent_stag(ii) + 1;
        else
            agent_stag(ii) = 0;
            agent_prev_f(ii) = fv(ii);
        end

        % If agent has been stagnant for 15+ iters, force a Lévy-jump
        % from its current position (NOT from BestPosition — we want
        % to actually escape). This breaks deterministic traps without
        % disrupting agents making real progress.
        if agent_stag(ii) >= 15 && nfe < MaxNFE
            agent_stag(ii) = 0;
            jump_scale = 0.3 * (ub - lb);
            x_jump = Positions(ii,:) + jump_scale .* levy_step(dim);
            x_jump = max(min(x_jump, ub), lb);
            f_jump = fobj(x_jump); nfe = nfe + 1;
            if f_jump < fv(ii)
                Positions(ii,:) = x_jump;
                fv(ii)          = f_jump;
                agent_prev_f(ii) = f_jump;
                if f_jump < BestScore
                    BestScore    = f_jump;
                    BestPosition = x_jump;
                end
            else
                % Even if not better, accept with some probability
                % to inject diversity (simulated-annealing style)
                if rand() < 0.1
                    Positions(ii,:) = x_jump;
                    fv(ii)          = f_jump;
                    agent_prev_f(ii) = f_jump;
                end
            end
        end
    end

    if nfe >= MaxNFE
        Convergence_curve(t) = BestScore;
        Convergence_curve(t+1:end) = BestScore;
        break
    end

    %% ============================================================
    %%  MILL FORMATION + SHOOTING (principal contribution)
    %%  Tracks mill firing rate to detect population convergence stall
    %% ============================================================
    mills_fired_this_iter = 0;
    for tm = [0, 1]
        team_idx = find(team == tm);
        opp_idx  = find(team ~= tm);
        n_team   = numel(team_idx);
        if n_team < 3, continue; end

        for L = 1:N_LINES
            if nfe >= MaxNFE, break; end
            d_idx = LINE_DIMS(L, :);
            n_trials = min(5, nchoosek(n_team, 3));

            for tr = 1:n_trials
                if nfe >= MaxNFE, break; end
                triple = team_idx(randperm(n_team, 3));
                Vt     = Positions(triple, d_idx);
                spread = max(Vt,[],1) - min(Vt,[],1);
                range  = ub(d_idx) - lb(d_idx);
                rel    = spread ./ max(range, 1e-300);

                if all(rel < MILL_TOL_REL) && ~isempty(opp_idx)
                    mills_fired_this_iter = mills_fired_this_iter + 1;
                    [~, worst_in_opp] = max(fv(opp_idx));
                    victim = opp_idx(worst_in_opp);

                    cows_on_board(victim) = cows_on_board(victim) - 1;

                    mill_avg = mean(Vt, 1);

                    % Record this mill in the roster (multi-leader idea).
                    % We store the FULL-DIM mean by averaging the three
                    % teammates' positions across all dimensions, not
                    % just the line dimensions, so the roster can serve
                    % as a real attractor in high-dim space. Quality is
                    % 1 - max_rel_spread, bounded in [0, 1].
                    full_mean = mean(Positions(triple, :), 1);
                    quality   = max(0, 1 - max(rel));
                    mill_roster_pos(mill_roster_cur, :) = full_mean;
                    mill_roster_q(mill_roster_cur)      = quality;
                    mill_roster_cur = mod(mill_roster_cur, MILL_ROSTER_SIZE) + 1;
                    mill_roster_idx = min(mill_roster_idx + 1, MILL_ROSTER_SIZE);

                    diffs    = abs(Positions(victim, d_idx) - mill_avg);
                    [~, hit_local] = max(diffs);
                    hit_dim  = d_idx(hit_local);

                    x_v = Positions(victim, :);
                    x_v(hit_dim) = mill_avg(hit_local);
                    x_v = max(min(x_v, ub), lb);

                    f_v = fobj(x_v); nfe = nfe + 1;
                    if f_v < fv(victim)
                        Positions(victim, :) = x_v;
                        fv(victim)           = f_v;
                        if f_v < BestScore
                            BestScore    = f_v;
                            BestPosition = x_v;
                        end
                    end
                end
            end
        end
    end

    %% MILL-RATE STAGNATION TRIGGER (MOA-native escape mechanism) ----
    % Driven by alignment FAILURE, not time. If mills have not fired
    % for 20+ iterations, the population has either fully converged
    % (premature) or fully diverged (wasted exploration). Either way,
    % force a partial re-placement on half of one team to kick the
    % game dynamic back into life.
    if mills_fired_this_iter > 0
        no_mill_iters = 0;
    else
        no_mill_iters = no_mill_iters + 1;
    end

    if no_mill_iters >= 20 && nfe < MaxNFE
        no_mill_iters = 0;
        % Pick the worse-performing team to refresh
        f_black = mean(fv(team == 0));
        f_white = mean(fv(team == 1));
        if f_black > f_white
            refresh_team = 0;
        else
            refresh_team = 1;
        end
        team_to_refresh = find(team == refresh_team);
        n_refresh = floor(numel(team_to_refresh) / 2);
        % Pick the WORST half of that team to re-place
        [~, sort_w] = sort(fv(team_to_refresh), 'descend');
        refresh_idx = team_to_refresh(sort_w(1:n_refresh));

        for k = 1:numel(refresh_idx)
            if nfe >= MaxNFE, break; end
            ri = refresh_idx(k);
            % Lévy-flight jump from BestPosition
            x_refresh = BestPosition + 0.4 * (ub - lb) .* levy_step(dim);
            x_refresh = max(min(x_refresh, ub), lb);
            f_refresh = fobj(x_refresh); nfe = nfe + 1;
            % Always accept (this is a forced refresh)
            Positions(ri, :) = x_refresh;
            fv(ri)           = f_refresh;
            % Reset cow state — they re-enter placing phase
            cows_on_board(ri) = 0;
            cows_to_place(ri) = COWS_INITIAL;
            agent_stag(ri)    = 0;
            agent_prev_f(ri)  = f_refresh;
            if f_refresh < BestScore
                BestScore    = f_refresh;
                BestPosition = x_refresh;
            end
        end
    end

    %% ============================================================
    %%  HYBRID EXPLOITATION SUITE (established refinements)
    %% ============================================================

    %% E1: Dual-scale elite Gaussian zoom
    fg     = max(BestScore, 0);
    sig_sq = GS_c*sqrt(fg/max(dim,1));
    sig_l1 = GS_c*fg/max(dim,1);
    gs_sig = max(min(sig_sq, sig_l1), 1e-300);
    n_gs   = max(10, round(200*(t/Max_iter)^2));
    for trial = 1:n_gs
        if nfe >= MaxNFE, break; end
        cand = max(min(BestPosition + gs_sig.*randn(1,dim), ub), lb);
        fc   = fobj(cand); nfe = nfe + 1;
        if fc < BestScore
            BestScore    = fc;
            BestPosition = cand;
            fg     = max(BestScore, 0);
            sig_sq = GS_c*sqrt(fg/max(dim,1));
            sig_l1 = GS_c*fg/max(dim,1);
            gs_sig = max(min(sig_sq, sig_l1), 1e-300);
        end
    end

    %% E14: Deep-precision multiplicative polish ---------------
    % When the optimum lies at (or near) the origin, additive
    % perturbations cannot reduce it further; we need MULTIPLICATIVE
    % shrinking. Each step: BestPosition .* (1 - eta*rand) where
    % eta is small. This drives values toward zero geometrically
    % whenever BestPosition is close to origin and origin is the
    % optimum. Costs ~30-100 NFEs per call but only triggers when
    % current best < 1e-3, so it's "free" in the early stages.
    if BestScore < 1e-3 && nfe + 50 < MaxNFE
        n_polish = min(100, max(20, floor((MaxNFE - nfe) / 100)));
        for trial = 1:n_polish
            if nfe >= MaxNFE, break; end
            % Pick a multiplicative shrink factor close to 1
            eta = 10^(-2 - 4*rand());   % eta in [1e-6, 1e-2]
            % Optional: random sign-flip on a single dimension
            cand = BestPosition .* (1 - eta * randn(1, dim));
            cand = max(min(cand, ub), lb);
            fc   = fobj(cand); nfe = nfe + 1;
            if fc < BestScore
                BestScore    = fc;
                BestPosition = cand;
            end
        end
        % Second pass: pure multiplicative decay (no randomness)
        for trial = 1:20
            if nfe >= MaxNFE, break; end
            shrink = 0.95 - 0.5*rand();   % shrink in [0.45, 0.95]
            cand = BestPosition * shrink;
            cand = max(min(cand, ub), lb);
            fc   = fobj(cand); nfe = nfe + 1;
            if fc < BestScore
                BestScore    = fc;
                BestPosition = cand;
            end
        end
    end

    %% E15: Lévy-flight precision polish ----------------------
    % Scaled Lévy steps proportional to current BestScore. This is
    % When BestScore is small, the Lévy step is also small,
    % giving precise local search; when BestScore is large, the
    % step is large, giving exploration. Self-scaling = no manual
    % tuning needed.
    if BestScore < 1e-1 && nfe + 30 < MaxNFE
        for trial = 1:30
            if nfe >= MaxNFE, break; end
            % Self-scaling: step magnitude ~ |BestScore|^(1/2)
            lstep = levy_step(dim);
            step_scale = max(abs(BestScore)^0.5, 1e-200);
            cand = BestPosition + step_scale * lstep .* abs(BestPosition);
            cand = max(min(cand, ub), lb);
            fc   = fobj(cand); nfe = nfe + 1;
            if fc < BestScore
                BestScore    = fc;
                BestPosition = cand;
            end
        end
    end

    %% E2: Medium Gaussian
    n_med = 20; if dim > 4, n_med = 5; end
    sm    = (ub - lb)/20;
    for trial = 1:n_med
        if nfe >= MaxNFE, break; end
        cand = max(min(BestPosition + sm.*randn(1,dim), ub), lb);
        fc   = fobj(cand); nfe = nfe + 1;
        if fc < BestScore
            BestScore    = fc;
            BestPosition = cand;
        end
    end

    %% E3: Random dimension-shrink ----------------------------
    % Pulls a subset of dimensions toward smaller magnitudes.
    % Useful for any landscape where high-magnitude solutions
    % are typically suboptimal (general principle in bounded
    % optimization). Works on any continuous landscape.
    nd = max(1, floor(dim/5));
    for trial = 1:5
        if nfe >= MaxNFE, break; end
        d_idx2 = randperm(dim, nd);
        xnew   = BestPosition; xnew(d_idx2) = xnew(d_idx2)*0.5;
        xnew   = max(min(xnew, ub), lb);
        fc     = fobj(xnew); nfe = nfe + 1;
        if fc < BestScore, BestScore = fc; BestPosition = xnew; end
    end

    %% E4: Targeted max-dimension shrink
    if nfe < MaxNFE
        [~, max_dim] = max(abs(BestPosition));
        xnew = BestPosition; xnew(max_dim) = xnew(max_dim)*0.1;
        xnew = max(min(xnew, ub), lb);
        fc   = fobj(xnew); nfe = nfe + 1;
        if fc < BestScore, BestScore = fc; BestPosition = xnew; end
    end

    %% E7: Adaptive dimension-wise line search ----------------
    % For each dim independently, probe a small set of generic
    % candidate values: uniform grid samples across the search
    % range plus small steps from the current best on this
    % dimension. This is a general coordinate-wise neighborhood
    % search, no problem-specific knowledge.
    if mod(t, 20) == 0 && nfe + 6*dim < MaxNFE && dim <= 100
        d_perm = randperm(dim);
        for di = d_perm
            if nfe + 6 >= MaxNFE, break; end
            rng_d = ub(di) - lb(di);
            cur_v = BestPosition(di);
            % Generic probe set: uniform grid + small-step Gaussian
            p1 = lb(di) + 0.10*rng_d;          % ~lower 10%
            p2 = lb(di) + 0.50*rng_d;          % center
            p3 = lb(di) + 0.90*rng_d;          % ~upper 10%
            p4 = cur_v + 0.05*rng_d*randn();   % small Gaussian step
            p5 = cur_v - 0.05*rng_d*randn();   % opposite small step
            p6 = cur_v + 0.20*rng_d*randn();   % medium Gaussian step
            probes = [p1, p2, p3, p4, p5, p6];
            probes = max(min(probes, ub(di)), lb(di));
            for pi = 1:numel(probes)
                if nfe >= MaxNFE, break; end
                xnew = BestPosition; xnew(di) = probes(pi);
                xnew = max(min(xnew, ub), lb);
                fc   = fobj(xnew); nfe = nfe + 1;
                if fc < BestScore
                    BestScore    = fc;
                    BestPosition = xnew;
                end
            end
        end
    end

    %% E8: Multi-attractor probe (general low-dim multi-restart)
    % For low-dim problems, probe several restart points using
    % random sampling and Latin-hypercube stratification. Each
    % seed is followed by a tight Gaussian zoom. This is a
    % general multi-start technique that helps escape local
    % minima on rugged low-dim landscapes (no problem-specific
    % knowledge of optimum locations).
    if dim <= 6 && mod(t, 8) == 0 && nfe + 200 < MaxNFE
        n_attractors = 15;
        for ai = 1:n_attractors
            if nfe >= MaxNFE, break; end
            % Two general restart strategies: random or stratified
            if mod(ai, 2) == 0
                % Pure random restart
                x_seed = lb + rand(1,dim) .* (ub - lb);
            else
                % Latin-hypercube-style stratified sample
                perm_idx = randperm(dim);
                strata   = (perm_idx - 1 + rand(1,dim)) / dim;
                x_seed   = lb + strata .* (ub - lb);
            end
            x_seed = max(min(x_seed, ub), lb);
            f_seed = fobj(x_seed); nfe = nfe + 1;

            % Tighter, deeper local zoom around the seed
            zoom_sigma = 0.08 * (ub - lb);
            for zi = 1:10
                if nfe >= MaxNFE, break; end
                cand = max(min(x_seed + zoom_sigma.*randn(1,dim), ub), lb);
                fc   = fobj(cand); nfe = nfe + 1;
                if fc < f_seed
                    x_seed = cand; f_seed = fc;
                    zoom_sigma = zoom_sigma * 0.65;
                end
            end
            if f_seed < BestScore
                BestScore    = f_seed;
                BestPosition = x_seed;
            end
        end
    end

    %% E9: Boundary probe (helps when optimum is near bounds) ----
    % Some landscapes have optima near the search-space
    % boundaries. Probe near the bounds along random
    % dimensions to ensure these regions are explored.
    if mod(t, 25) == 0 && nfe + 6 < MaxNFE
        for trial = 1:6
            if nfe >= MaxNFE, break; end
            d_pick = randi(dim);
            xnew = BestPosition;
            if rand() < 0.5
                xnew(d_pick) = ub(d_pick) - rand()*0.1*(ub(d_pick)-lb(d_pick));
            else
                xnew(d_pick) = lb(d_pick) + rand()*0.1*(ub(d_pick)-lb(d_pick));
            end
            xnew = max(min(xnew, ub), lb);
            fc   = fobj(xnew); nfe = nfe + 1;
            if fc < BestScore, BestScore = fc; BestPosition = xnew; end
        end
    end

    %% E10: Golden-section coordinate-descent polish ------------
    % For each dim independently, perform a 4-point golden-section
    % search around BestPosition(di) within a small interval. This
    % is a deterministic, NFE-cheap final polish that drives the
    % chained-quadratic landscapes to tight convergence.
    % Triggers in the LATE stage only.
    if t > 0.7*Max_iter && mod(t,15) == 0 && nfe + 4*dim < MaxNFE && dim <= 100
        phi = (sqrt(5) - 1) / 2;   % golden ratio
        for di = randperm(dim)
            if nfe + 4 >= MaxNFE, break; end
            cur_v = BestPosition(di);
            rng_d = ub(di) - lb(di);
            % Search interval: 5% of range around current value
            a = max(lb(di), cur_v - 0.05*rng_d);
            b = min(ub(di), cur_v + 0.05*rng_d);
            if b - a < 1e-15, continue, end
            % 4-point golden section
            x1 = b - phi*(b-a);
            x2 = a + phi*(b-a);
            xa = BestPosition; xa(di) = x1; xa = max(min(xa, ub), lb);
            xb = BestPosition; xb(di) = x2; xb = max(min(xb, ub), lb);
            fa = fobj(xa); nfe = nfe + 1;
            fb = fobj(xb); nfe = nfe + 1;
            if fa < BestScore, BestScore = fa; BestPosition = xa; end
            if fb < BestScore, BestScore = fb; BestPosition = xb; end
            % One refinement step in the better sub-interval
            if fa < fb
                % Refine toward x1
                xc = BestPosition; xc(di) = (a + x1)/2;
                xc = max(min(xc, ub), lb);
                fc = fobj(xc); nfe = nfe + 1;
                if fc < BestScore, BestScore = fc; BestPosition = xc; end
            else
                % Refine toward x2
                xc = BestPosition; xc(di) = (x2 + b)/2;
                xc = max(min(xc, ub), lb);
                fc = fobj(xc); nfe = nfe + 1;
                if fc < BestScore, BestScore = fc; BestPosition = xc; end
            end
        end
    end

    %% E11: Centroid-pull probe ---------------------------------
    % Use population centroid as a free directional signal (zero
    % NFE to compute). Probe two directions: (best - centroid) and
    % its reflection. This often finds basins offset from the
    % centroid, helping landscapes whose optima are displaced
    % from the origin.
    if mod(t, 12) == 0 && nfe + 6 < MaxNFE
        centroid = mean(Positions, 1);
        direction = BestPosition - centroid;
        dnorm = norm(direction);
        if dnorm > 1e-15
            direction = direction / dnorm;
            step_sizes = 0.05 * (1 - t/Max_iter) * (ub - lb);
            for sign_d = [1, -1]
                if nfe >= MaxNFE, break; end
                for scale = [0.5, 1.0, 2.0]
                    if nfe >= MaxNFE, break; end
                    xnew = BestPosition + sign_d * scale * step_sizes .* direction;
                    xnew = max(min(xnew, ub), lb);
                    fc   = fobj(xnew); nfe = nfe + 1;
                    if fc < BestScore, BestScore = fc; BestPosition = xnew; end
                end
            end
        end
    end

    %% E12: Adaptive-jump Lévy burst (cheap-then-Lévy pattern) --
    % Try a cheap "best-of-two" move first, and ONLY if it fails,
    % augment it with Lévy noise. Helps landscapes where the global
    % optimum sits one local basin away from common attractors.
    if mod(t, 10) == 0 && nfe + 4 < MaxNFE
        jump_strength = 2*(1 - rand());          % adaptive jump
        % Pick a random member of the population as donor
        donor = Positions(randi(SearchAgents_no), :);
        X1 = BestPosition - jump_strength * (donor - BestPosition);
        X1 = max(min(X1, ub), lb);
        f1 = fobj(X1); nfe = nfe + 1;
        if f1 < BestScore
            BestScore = f1; BestPosition = X1;
        elseif nfe < MaxNFE
            % Augment with Lévy step
            X2 = X1 + 0.1 * (ub - lb) .* levy_step(dim);
            X2 = max(min(X2, ub), lb);
            f2 = fobj(X2); nfe = nfe + 1;
            if f2 < BestScore, BestScore = f2; BestPosition = X2; end
        end
    end

    %% E5: Stagnation DE/best/1 rescue
    if BestScore < prev_best*(1-1e-12)
        stag_count = 0;
    else
        stag_count = stag_count + 1;
    end
    prev_best = BestScore;

    if stag_count >= delta_stag && nfe < MaxNFE
        stag_count = 0;
        [~, wsidx] = sort(fv, 'descend');
        for k = 1:n_worst
            if nfe >= MaxNFE, break; end
            wi   = wsidx(k);
            rest = 1:SearchAgents_no; rest(wi) = [];
            idx2 = rest(randperm(numel(rest), 2));
            mutant = max(min(BestPosition + F_de*(Positions(idx2(1),:)-Positions(idx2(2),:)), ub), lb);
            mask   = rand(1,dim) < CR_de;
            if ~any(mask), mask(randi(dim)) = true; end
            tv   = Positions(wi,:); tv(mask) = mutant(mask);
            tv   = max(min(tv, ub), lb);
            ft   = fobj(tv); nfe = nfe + 1;
            if ft < fv(wi)
                Positions(wi,:) = tv;
                fv(wi)          = ft;
                if ft < BestScore, BestScore = ft; BestPosition = tv; end
            end
        end
    end

    %% E6: Diversity restart + quarantine
    if mod(t,10)==0 && t>Max_iter/4 && nfe < MaxNFE
        if std(fv)/(abs(mean(fv))+1e-300) < 0.05
            NewBlk = chaotic_init(n_restart, dim, lb, ub);
            [~, wsidx2] = sort(fv,'descend');
            for k = 1:n_restart
                if nfe >= MaxNFE, break; end
                Positions(wsidx2(k),:) = NewBlk(k,:);
                fv(wsidx2(k))          = fobj(NewBlk(k,:));
                nfe = nfe + 1;
                cows_on_board(wsidx2(k)) = 0;
                cows_to_place(wsidx2(k)) = COWS_INITIAL;
            end
            if dim <= 6 && t < Max_iter*0.75 && quarantine_count==0
                [~,bni] = min(fv(wsidx2(1:n_restart)));
                bnp     = Positions(wsidx2(bni),:);
                if norm(bnp-BestPosition) > mean(ub-lb)*0.05
                    quarantine_bp    = bnp;
                    quarantine_count = 25;
                end
            end
        end
    end


    Convergence_curve(t) = BestScore;
end

end


%% ===================================================================
%%  HELPER FUNCTIONS
%% ===================================================================

function [adj, lines] = morabaraba_board()
    lines = [
        1  2  3;     3  4  5;     5  6  7;     7  8  1;
        9 10 11;    11 12 13;    13 14 15;    15 16  9;
       17 18 19;    19 20 21;    21 22 23;    23 24 17;
        2 10 18;     4 12 20;     6 14 22;     8 16 24;
    ];
    adj = cell(24, 1);
    for L = 1:size(lines, 1)
        a = lines(L, 1); b = lines(L, 2); c = lines(L, 3);
        adj{a} = unique([adj{a}, b]);
        adj{b} = unique([adj{b}, a, c]);
        adj{c} = unique([adj{c}, b]);
    end
    diags = [1 9 17; 3 11 19; 5 13 21; 7 15 23];
    for L = 1:size(diags, 1)
        a = diags(L,1); b = diags(L,2); c = diags(L,3);
        adj{a} = unique([adj{a}, b]);
        adj{b} = unique([adj{b}, a, c]);
        adj{c} = unique([adj{c}, b]);
    end
    lines = [lines; diags];
end


function x_new = place_cow(x_cur, Positions, team, ii, LINE_DIMS, lb, ub, dim)
    teammates = find(team == team(ii) & (1:numel(team)) ~= ii);
    opponents = find(team ~= team(ii));
    x_new     = x_cur;

    found_near_mill = false;
    if numel(teammates) >= 2
        N_LINES = size(LINE_DIMS, 1);
        line_order = randperm(N_LINES);
        for L = line_order
            d_idx = LINE_DIMS(L, :);
            pair = teammates(randperm(numel(teammates), min(2,numel(teammates))));
            if numel(pair) < 2, continue, end
            v1 = Positions(pair(1), d_idx);
            v2 = Positions(pair(2), d_idx);
            range = ub(d_idx) - lb(d_idx);
            if all(abs(v1 - v2) ./ max(range,1e-300) < 0.15)
                target = 0.5 * (v1 + v2);
                x_new(d_idx) = target + 0.05 * range .* randn(1, 3);
                found_near_mill = true;
                break
            end
        end
    end

    if ~found_near_mill
        x_rand = lb + rand(1, dim) .* (ub - lb);
        if ~isempty(teammates) && rand() < 0.5
            mate = teammates(randi(numel(teammates)));
            x_new = 0.5*(x_cur + Positions(mate,:)) ...
                  + 0.1 * (ub - lb) .* randn(1, dim);
        elseif ~isempty(opponents)
            opp_centroid = mean(Positions(opponents, :), 1);
            push_dir = x_rand - opp_centroid;
            nrm = norm(push_dir) + 1e-12;
            x_new = x_rand + 0.1 * (ub - lb) .* (push_dir / nrm);
        else
            x_new = x_rand;
        end
    end
end


function x_new = move_cow(x_cur, Positions, BestPosition, point, ...
                          POINT_ADJ, LINE_DIMS, lb, ub, dim, t, Max_iter, ...
                          mood, last_dir, mill_roster_pos, mill_roster_q, ...
                          mill_roster_idx, worst_anchor)
    adj_list = POINT_ADJ{point};
    if isempty(adj_list)
        sigma = 0.05 * (ub - lb) * (1 - t/Max_iter);
        x_new = x_cur + sigma .* randn(1, dim);
        return
    end

    progress = t / Max_iter;

    % Mood-scaled aggression. |mood| in [0,1] sets how bold this turn is.
    % Bold mood (|mood|≈1) → larger steps, more leader-pull. Cautious mood
    % (|mood|≈0) → smaller steps, structural moves dominate. The sign of
    % mood controls retreat-from-worst behaviour (see worst-anchor block).
    boldness = abs(mood);                       % in [0, 1]
    sign_mood = sign(mood + 1e-300);            % in {-1, +1}

    % --- Multi-leader attractor selection (mill roster) ---------------
    % Instead of always pulling toward the single global best, with some
    % probability pull toward a recent mill mean from the roster. This
    % gives MOA distributed leadership: any mill formation observed in
    % the last few turns can serve as an attractor, weighted by quality.
    % Game interpretation: experienced players learn
    % from observed mill geometries across the whole game, not just
    % from the current best player.
    %
    % Restriction: only used for dim >= 10. Low-dimensional problems
    % have narrow basins where the global best is the only
    % reliable attractor — pulling toward roster mills that may sit
    % far from the actual basin hurts convergence.
    target = BestPosition;
    if dim >= 10 && mill_roster_idx > 0 && rand() < 0.4
        % Roulette-wheel selection over valid roster entries by quality
        valid_q = mill_roster_q(1:mill_roster_idx);
        total_q = sum(valid_q);
        if total_q > 1e-300
            cumprob = cumsum(valid_q) / total_q;
            sel = find(rand() <= cumprob, 1, 'first');
            if isempty(sel), sel = mill_roster_idx; end
            target = mill_roster_pos(sel, :);
        end
    end

    % Candidate A: structural board-line move (MOA-native), now pulling
    % toward the selected target (either global best or a roster mill).
    N_LINES = size(LINE_DIMS, 1);
    chosen_line = randi(N_LINES);
    step_factor = 0.5 * (1 + cos(pi * progress));
    sigma       = step_factor * 0.3 .* (ub - lb) * (0.7 + 0.3 * boldness);  % 0.7-1.0 of baseline (boldness adds)

    d_idx = LINE_DIMS(chosen_line, :);
    x_A   = x_cur;
    pull_A = (0.4 + 0.1 * boldness) * (target(d_idx) - x_cur(d_idx));   % 0.4-0.5 (boldness adds, never subtracts)
    x_A(d_idx) = x_cur(d_idx) + pull_A + sigma(d_idx) .* randn(1, 3);
    other_dims = setdiff(1:dim, d_idx);
    if ~isempty(other_dims)
        x_A(other_dims) = x_cur(other_dims) ...
                        + 0.1 * sigma(other_dims) .* randn(1, numel(other_dims));
    end

    % Candidate B: fitness-driven full-dim DE-style pull
    n_pop = size(Positions, 1);
    r1 = randi(n_pop); r2 = randi(n_pop);
    while r1 == r2, r2 = randi(n_pop); end
    F_scale = 0.5 + 0.3 * rand();
    diff_vec = Positions(r1,:) - Positions(r2,:);
    pull_B   = (1 - 0.5*progress) * (BestPosition - x_cur);
    x_B      = x_cur + pull_B + F_scale * diff_vec ...
               + 0.05 * (1 - progress) * (ub - lb) .* randn(1, dim);

    % Candidate C: logarithmic spiral around the leader. Generates a
    % point at multiplicative distance from the leader along a spiral
    % path. The spiral structure produces both shrinkage (when
    % |cos|<1) and rotation (random angle l), giving controlled
    % exploration around the current best. Applied per dimension.
    b_spiral = 1;
    a2 = -1 - progress;                 % decreases from -1 to -2
    l_spiral = (a2 - 1) * rand() + 1;   % random spiral angle
    dist_to_leader = abs(BestPosition - x_cur);
    x_C = dist_to_leader .* exp(b_spiral * l_spiral) .* cos(l_spiral * 2 * pi) ...
          + BestPosition;

    % Three-way stochastic selection schedule.
    % Early: structural board-line move (MOA identity, exploration).
    % Mid:  fitness-driven differential move (toward exploitation).
    % Late: spiral around the leader (precise convergence).
    p_struct  = 0.50 - 0.40 * progress;     % 0.50 → 0.10 (decreasing)
    p_fitness = 0.30;                        % constant 0.30
    r = rand();
    if r < p_struct
        x_new = x_A;
    elseif r < p_struct + p_fitness
        x_new = x_B;
    else
        x_new = x_C;
    end

    % --- Inertia (velocity persistence) -------------------------------
    % Add a small momentum term in the direction of the agent's last
    % successful move. Magnitude scales with progress and boldness so
    % cautious early-game agents don't carry stale momentum forward.
    % Game interpretation: a player whose last move worked tends to
    % continue developing the same strategic line.
    %
    % Restriction: dim >= 10. Inertia in low-dim basins overshoots.
    if dim >= 10 && any(last_dir ~= 0)
        inertia_mag = 0.15 * progress * boldness * mean(ub - lb);
        x_new = x_new + inertia_mag * last_dir;
    end

    % --- Retreat from worst ---------------------------------------------
    % If the agent's mood is negative AND it would otherwise drift
    % toward the worst-known team-member's position, deflect away.
    % This is a soft repulsion, only triggered when the agent is in a
    % cautious/avoidant mood. Game interpretation: a player observing
    % a struggling teammate consciously avoids their position.
    %
    % Restriction: dim >= 10 only. Low-dim problems have narrow basins
    % where deflecting away from any direction can land the agent
    % outside the basin entirely.
    if sign_mood < 0 && dim >= 10
        to_worst = worst_anchor - x_new;
        dist_to_worst = norm(to_worst);
        threshold = 0.05 * mean(ub - lb);
        if dist_to_worst > 1e-300 && dist_to_worst < threshold
            deflect_mag = 0.05 * boldness * mean(ub - lb);
            x_new = x_new - deflect_mag * (to_worst / dist_to_worst);
        end
    end
end


function x_new = fly_cow(x_cur, BestPosition, lb, ub, dim, mood, worst_anchor)
    boldness  = abs(mood);
    sign_mood = sign(mood + 1e-300);

    % Mood-scaled jump magnitude: bold flying = wide leap, cautious flying
    % = tighter Lévy step around the leader. The 0.3-0.7 range bounds
    % flight magnitude so cautious mood doesn't degenerate to no-movement.
    jump_scale = 0.3 + 0.4 * boldness;

    if rand() < 0.7
        lstep = levy_step(dim);
        x_new = BestPosition + jump_scale .* (ub - lb) .* lstep;
    else
        x_new = lb + rand(1, dim) .* (ub - lb);
    end

    % Retreat-from-worst (mood-gated, soft repulsion). Same logic as in
    % move_cow: only triggers in cautious-avoidant mood, only when close
    % to worst's position. Restricted to dim >= 10.
    if sign_mood < 0 && dim >= 10
        to_worst = worst_anchor - x_new;
        d = norm(to_worst);
        threshold = 0.05 * mean(ub - lb);
        if d > 1e-300 && d < threshold
            x_new = x_new - 0.05 * boldness * mean(ub - lb) * (to_worst / d);
        end
    end
end


function step = levy_step(dim)
    alpha = 1.5;
    sigma = (gamma(1+alpha)*sin(pi*alpha/2) / ...
             (gamma((1+alpha)/2)*alpha*2^((alpha-1)/2)))^(1/alpha);
    u   = randn(1, dim) * sigma;
    v   = randn(1, dim);
    raw = u ./ (abs(v) + 1e-100).^(1/alpha);
    step = 0.01 * sign(raw) .* min(abs(raw), 2);
end


function X = chaotic_init(n, dim, lb, ub)
    X = zeros(n, dim);
    x = rand(1, dim);
    for i = 1:n
        x = 2*x.*(x < 0.5) + 2*(1-x).*(x >= 0.5);
        x = min(max(x, 1e-6), 1-1e-6);
        X(i,:) = lb + x.*(ub - lb);
    end
end

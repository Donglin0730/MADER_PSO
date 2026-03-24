function [ GlobalBest, fitness_history ] = MADER_PSO( param, model, fobj, X, Y, Z, threatRegions_km, signalTowers_km, wind_u, wind_v )

% -------------------------------------------------------------------------
% MADER_PSO:适用于无人机紧急救援路径规划的自适应多策略粒子群优化算法
% 
% 算法组成:
% 1. MAB-Social PSO:基于多臂老虎机(UCB)的社会学习策略。
% 2. 自适应多样性 (AD):监控种群半径并触发扰动，防止早熟。
% 3. ER-GAN (精英修复):结合瓶颈诊断与 GAN 生成基因的混合修复机制。
% -------------------------------------------------------------------------

%% 1.PSO参数设置
N = param.MaxIt;             %迭代次数
M = param.nPop;              %粒子种群数量
pointsPerSegment = model.pointsPerSegment; %路径控制点数量
totalDim = model.nVar;       %粒子总维度
HARD_CONSTRAINT_PENALTY = 50; %硬约束惩罚值

%提取搜索空间边界
posBound = [model.LowerBound', model.UpperBound']; 

%速度限制
alpha_vel = 0.1;
velBound = [-alpha_vel * (posBound(:, 2) - posBound(:, 1)), alpha_vel * (posBound(:, 2) - posBound(:, 1))];

%% 2.核心模块初始化 (MAB&GAN)

% --- MAB社会引导模块 ---
teacher_pool = struct('name', {'向 alpha 学习', '向 beta 学习', '向 delta 学习', '向随机精英学习'});
NUM_TEACHERS = length(teacher_pool);
EXPLORATION_CONSTANT = sqrt(2); %UCB探索系数

% --- GAN精英基因生成器模块 ---
is_gan_trained = false;
GAN_DATA_COLLECTION_THRESHOLD = 200; 
gan_data_buffer = []; 
generatorNet = []; 
latentDim = 64; %GAN输入噪声维度

% --- 多样性监控阈值 ---
search_space_diagonal = norm(posBound(:,2) - posBound(:,1));
DIVERSITY_THRESHOLD_RATIO = 0.15; 
diversity_threshold = search_space_diagonal * DIVERSITY_THRESHOLD_RATIO;%设置阈值为搜索空间对角线的15%，可根据实际情况调节

%% 3.种群初始化
empty_mab_stats = struct('total_reward', zeros(1, NUM_TEACHERS), 'usage_count', zeros(1, NUM_TEACHERS));
particles = repmat(struct('pos', zeros(1, totalDim), 'v', zeros(1, totalDim), ...
                           'fitness', inf, 'Best_pos', [], 'Best_fitness', inf, ...
                           'MAB_stats', empty_mab_stats), M, 1);

GlobalBest.pos = [];
GlobalBest.fitness = inf;

disp('正在初始化种群...');
for i = 1:M
    %随机初始化位置(考虑地形高度)
    for p = 1:pointsPerSegment
        idx_start = (p-1)*3 + 1;
        px = unifrnd(posBound(idx_start, 1), posBound(idx_start, 2));
        py = unifrnd(posBound(idx_start+1, 1), posBound(idx_start+1, 2));
        terrain_z = interp2(X, Y, Z, px, py);
        pz = terrain_z + unifrnd(0.05, 0.3);
        particles(i).pos(idx_start : idx_start+2) = [px, py, pz];
    end
    
    %评估初始适应度
    particles(i).fitness = fobj(particles(i).pos);
    particles(i).Best_pos = particles(i).pos;
    particles(i).Best_fitness = particles(i).fitness;
    
    %更新全局最优
    if particles(i).Best_fitness < GlobalBest.fitness
        GlobalBest.pos = particles(i).Best_pos;
        GlobalBest.fitness = particles(i).Best_fitness;
    end
end

fitness_history = zeros(N, 1);

%% 4.PSO主循环
w_max = 0.9; w_min = 0.4;
c1_init = 2; c1_final = 0.5;
c2_init = 0.5; c2_final = 2;

for iter = 1:N
    %更新动态系数
    w = w_max - (w_max - w_min) * (iter / N);
    c1 = c1_init + (c1_final - c1_init) * (iter / N);
    c2 = c2_init + (c2_final - c2_init) * (iter / N);
    
    % --- 策略1:自适应多样性(AD)模块 ---
    if GlobalBest.fitness < 1e9
        all_particle_pos = vertcat(particles.pos);
        centroid = mean(all_particle_pos, 1);
        distances_to_centroid = sqrt(sum((all_particle_pos - centroid).^2, 2));
        average_population_radius = mean(distances_to_centroid);
        %判断种群状态是否小于设置的多样性监控阈值（即种群粒子过于聚集）
        if average_population_radius < diversity_threshold
            %触发多样性增强:扰动后50%的非精英粒子
            [~, sorted_by_fitness] = sort([particles.fitness], 'ascend');
            num_elites_to_keep = ceil(M * 0.5);
            indices_to_perturb = sorted_by_fitness(num_elites_to_keep+1 : end);

            for i_p = 1:length(indices_to_perturb)
                idx = indices_to_perturb(i_p);
                rand_factor = rand;
                inter_pos = particles(idx).Best_pos * rand_factor + GlobalBest.pos * (1-rand_factor);
                perturbation = (posBound(:, 2)' - posBound(:, 1)') .* 0.2 .* (rand(1, totalDim) - 0.5);
                particles(idx).pos = max(min(inter_pos + perturbation, posBound(:, 2)'), posBound(:, 1)');%采用精英引导和随机跳跃的方式结合进行扰动
            end
        end
    end

    % --- 选出社会引导个体(Alpha, Beta, Delta) ---
    all_pbest_fitness = [particles.Best_fitness];
    [~, sorted_indices] = sort(all_pbest_fitness);
    alpha_pos = particles(sorted_indices(1)).Best_pos;
    beta_pos  = particles(sorted_indices(2)).Best_pos;
    delta_pos = particles(sorted_indices(3)).Best_pos;
    
    % --- GAN数据收集与在线训练 ---
    if GlobalBest.fitness < HARD_CONSTRAINT_PENALTY && ~is_gan_trained
        %收集前三名精英粒子的基因片段
        elite_paths = [alpha_pos; beta_pos; delta_pos];
        for i_path = 1:size(elite_paths, 1)
            path_genes = reshape(elite_paths(i_path, :), 3, [])'; 
            gan_data_buffer = [gan_data_buffer; path_genes];
        end
        %达到设定的阈值则进行GAN训练
        if size(gan_data_buffer, 1) >= GAN_DATA_COLLECTION_THRESHOLD
            gene_posBound = posBound(1:3, :); 
            generatorNet = trainEliteGeneGAN(gan_data_buffer, gene_posBound, latentDim);
            is_gan_trained = true; 
            gan_data_buffer = []; 
            disp(['第 ', num2str(iter), ' 代: GAN 训练完成并集成。']);
        end
    end
    
    % --- 策略2:MAB-Social粒子状态更新 ---
    num_elites = ceil(M * 0.1); %前10%作为随机精英池
    elite_indices = sorted_indices(1:num_elites);

    for i = 1:M
        pbest_fit_before = particles(i).Best_fitness;

        %根据UCB评分选择社会学习对象(择师)
        ucb_scores = zeros(1, NUM_TEACHERS);
        total_selections = sum(particles(i).MAB_stats.usage_count);

        for teacher_idx = 1:NUM_TEACHERS
            if particles(i).MAB_stats.usage_count(teacher_idx) == 0
                ucb_scores(teacher_idx) = inf;
            else
                avg_reward = particles(i).MAB_stats.total_reward(teacher_idx) / particles(i).MAB_stats.usage_count(teacher_idx);
                exploration = EXPLORATION_CONSTANT * sqrt(log(total_selections + 1) / particles(i).MAB_stats.usage_count(teacher_idx));
                ucb_scores(teacher_idx) = avg_reward + exploration;
            end
        end
        [~, selected_teacher_idx] = max(ucb_scores);

        switch selected_teacher_idx
            case 1, teacher_pos = alpha_pos;
            case 2, teacher_pos = beta_pos;
            case 3, teacher_pos = delta_pos;
            case 4, rand_idx = elite_indices(randi(num_elites)); teacher_pos = particles(rand_idx).Best_pos;
        end
        
        %速度与位置更新
        particles(i).v = w * particles(i).v + c1*rand(1, totalDim).*(particles(i).Best_pos - particles(i).pos) ...
                         + c2*rand(1, totalDim).*(teacher_pos - particles(i).pos);
        particles(i).v = max(min(particles(i).v, velBound(:, 2)'), velBound(:, 1)');
        particles(i).pos = max(min(particles(i).pos + particles(i).v, posBound(:, 2)'), posBound(:, 1)');
        
        %评估与PBest更新
        particles(i).fitness = fobj(particles(i).pos);
        if particles(i).fitness < particles(i).Best_fitness
            reward = max(0, pbest_fit_before - particles(i).fitness);
            particles(i).Best_pos = particles(i).pos;
            particles(i).Best_fitness = particles(i).fitness;
        else
            reward = 0;
        end

        %更新MAB奖励统计
        particles(i).MAB_stats.total_reward(selected_teacher_idx) = particles(i).MAB_stats.total_reward(selected_teacher_idx) + reward;
        particles(i).MAB_stats.usage_count(selected_teacher_idx) = particles(i).MAB_stats.usage_count(selected_teacher_idx) + 1;
        
        %更新全局最优
        if particles(i).Best_fitness < GlobalBest.fitness
            GlobalBest.pos = particles(i).Best_pos;
            GlobalBest.fitness = particles(i).Best_fitness;
        end
    end
    
    % --- 策略3:ER混合精英修复模块 ---
    if GlobalBest.fitness < 1e9
        %获取瓶颈诊断信息(利用目标函数的第二个返回值)
        [~, diagnostics] = calCausalConstrainedFitness(GlobalBest.pos, model.startPos, model.goalPos, X, Y, Z, ...
                           threatRegions_km, signalTowers_km, wind_u, wind_v, HARD_CONSTRAINT_PENALTY);
        
        if isstruct(diagnostics) && isfield(diagnostics, 'point_penalties')
            %定位瓶颈基因位点
            [~, bottleneck_point_idx] = max(sum(diagnostics.point_penalties, 2));
            gene_idx = min(ceil(bottleneck_point_idx / (100/(pointsPerSegment + 1))), pointsPerSegment);
            dim_range = (gene_idx-1)*3+1 : gene_idx*3;
            
            %候选基因库构建
            %精英粒子的基因片段和一个随机基因片段
            cands = {alpha_pos(dim_range), beta_pos(dim_range), delta_pos(dim_range), ...
                     GlobalBest.pos(dim_range) + (posBound(dim_range,2)-posBound(dim_range,1))'*0.1.*randn(1,3)};
                     % --- 用已训练好的GAN生成器给出一个生成式基因 ---
            if is_gan_trained
                gen_gene = denormalizeGene(extractdata(predict(generatorNet, dlarray(randn(latentDim, 1), 'CB'))), posBound(dim_range,:));
                cands{end+1} = gen_gene';
            end
            
            %使用基因库进行修复，效果好则替换瓶颈基因，效果不好则丢弃该基因片段
            for k = 1:length(cands)
                tmp_pos = GlobalBest.pos;
                tmp_pos(dim_range) = cands{k};
                tmp_fit = fobj(tmp_pos);
                if tmp_fit < GlobalBest.fitness
                    GlobalBest.fitness = tmp_fit;
                    GlobalBest.pos = tmp_pos;
                    %同步更新种群最优
                    particles(sorted_indices(1)).Best_pos = tmp_pos;
                    particles(sorted_indices(1)).Best_fitness = tmp_fit;
                end
            end
        end
    end

    fitness_history(iter) = GlobalBest.fitness;
    disp(['迭代 ', num2str(iter), ': 最佳成本 = ', num2str(GlobalBest.fitness, '%.4f')]);
end

end

%% ================================================
%GAN训练函数
function net = trainEliteGeneGAN(data, gene_posBound, lDim)
    %GAN在线训练逻辑
    XTrain = dlarray(single(normalizeData(data, gene_posBound)'), 'CB');
    %生成器结构
    layersG = [featureInputLayer(lDim,'Name','in'), fullyConnectedLayer(64), reluLayer, ...
               fullyConnectedLayer(32), reluLayer, fullyConnectedLayer(3), tanhLayer];
    gen = dlnetwork(layerGraph(layersG));
    %判别器结构
    layersD = [featureInputLayer(3,'Name','in'), fullyConnectedLayer(32), leakyReluLayer(0.2), ...
               fullyConnectedLayer(16), leakyReluLayer(0.2), fullyConnectedLayer(1), sigmoidLayer];
    disc = dlnetwork(layerGraph(layersD));
    %Adam训练参数
    avgG = []; avgSqG = []; avgD = []; avgSqD = [];
    for ep = 1:500
        idx = randperm(size(XTrain,2), min(32, size(XTrain,2)));
        noise = dlarray(randn(lDim, length(idx)), 'CB');
        [gG, gD] = dlfeval(@modelGradients, gen, disc, XTrain(:,idx), noise);
        [disc.Learnables, avgD, avgSqD] = adamupdate(disc.Learnables, gD, avgD, avgSqD, ep, 0.0002);
        [gen.Learnables, avgG, avgSqG] = adamupdate(gen.Learnables, gG, avgG, avgSqG, ep, 0.0002);
    end
    net = gen;
end

function [gG, gD] = modelGradients(gen, disc, real, noise)
    %生成器根据噪声产生伪基因片段
    fake = predict(gen, noise);
    %判别器分别对真实样本和伪样本进行打分
    sR = predict(disc, real); 
    sF = predict(disc, fake);
    %计算判别器损失
    lossD = -mean(log(sR+eps)) - mean(log(1-sF+eps));
    %计算生成器损失
    lossG = -mean(log(sF+eps));
    %利用自动微分计算网络中可学习参数的梯度
    gG = dlgradient(lossG, gen.Learnables);
    gD = dlgradient(lossD, disc.Learnables);
end

%归一化
function norm_data = normalizeData(data, bounds)
    norm_data = 2 * (data - bounds(:, 1)') ./ (bounds(:, 2)' - bounds(:, 1)' + eps) - 1;
end

%反归一化
function real_gene = denormalizeGene(norm_gene, bounds)
    real_gene = (norm_gene' + 1) .* (bounds(:, 2)' - bounds(:, 1)') / 2 + bounds(:, 1)';
end
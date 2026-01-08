#include <iostream>
#include <vector>
#include <cmath>
#include <algorithm>
#include <random>
#include <ctime>
#include <iomanip>
#include <ale_interface.hpp>
#include "RamExtractor.hpp"

#ifdef __USE_SDL
  #include <SDL.h>
#endif

// --- Hyperparameters ---
const int POPULATION_SIZE = 20;
const int GENERATIONS = 250;
const double MUTATION_RATE = 0.05;
const double MUTATION_STRENGTH = 0.5;
const int ELITISM_COUNT = 2; // Keep top 2 unchanged

// Neural Net Structure
const int N_INPUT = 12;
const int N_HIDDEN = 16;
const int N_OUTPUT = 6;
const int TOTAL_WEIGHTS = (N_INPUT * N_HIDDEN) + N_HIDDEN + (N_HIDDEN * N_OUTPUT) + N_OUTPUT;

// --- Neural Network (Feed-Forward Only) ---
class NeuralNetwork {
public:
    std::vector<double> weights; // Flattened weights

    NeuralNetwork() {
        weights.resize(TOTAL_WEIGHTS);
    }

    void randomize(std::mt19937& rng) {
        std::normal_distribution<double> dist(0.0, 1.0);
        for(double& w : weights) w = dist(rng);
    }
    
    void save_weights(const std::string& filename) {
        std::ofstream file(filename);
        if(file.is_open()) {
            for(double w : weights) file << w << " ";
            file.close();
            std::cout << "Weights saved to " << filename << std::endl;
        }
    }

    void load_weights(const std::string& filename) {
        std::ifstream file(filename);
        if(file.is_open()) {
            for(double& w : weights) file >> w;
            file.close();
            std::cout << "Weights loaded from " << filename << std::endl;
        }
    }

    int predict(const std::vector<double>& inputs) const {
        // Unpack weights conceptually
        int idx = 0;
        
        // Input -> Hidden
        std::vector<double> hidden(N_HIDDEN);
        for(int j=0; j<N_HIDDEN; ++j) {
            double sum = weights[idx++]; // Bias B1
            for(int i=0; i<N_INPUT; ++i) {
                sum += inputs[i] * weights[idx++]; // W1
            }
            hidden[j] = (sum > 0) ? sum : 0.0; // ReLU
        }

        // Hidden -> Output
        std::vector<double> output(N_OUTPUT);
        for(int k=0; k<N_OUTPUT; ++k) {
            double sum = weights[idx++]; // Bias B2
            for(int j=0; j<N_HIDDEN; ++j) {
                sum += hidden[j] * weights[idx++]; // W2
            }
            output[k] = sum;
        }

        // Argmax
        int best = 0;
        double max_val = -1e9;
        for(int k=0; k<N_OUTPUT; ++k) {
            if(output[k] > max_val) { max_val = output[k]; best = k; }
        }
        return best;
    }
};

// --- Features (Reuse) ---
std::vector<double> extract_features(const GameState& state) {
    std::vector<double> f(N_INPUT, 0.0);
    f[0] = 1.0; // Bias
    f[1] = (double)(state.cannonX - 4) / 16.0;

    // Enemy Relative Positions
    f[2] = (state.enemy1X != -1) ? (double)(state.enemy1X - state.cannonX) / 32.0 : 0.0;
    f[3] = (state.enemy2X != -1) ? (double)(state.enemy2X - state.cannonX) / 32.0 : 0.0;
    f[4] = (state.enemy3X != -1) ? (double)(state.enemy3X - state.cannonX) / 32.0 : 0.0;

    // Projectile Info
    f[5] = (double)state.projectileActive;
    if (state.projectileActive) {
        f[6] = (double)(state.projectileX - state.cannonX) / 32.0;
        f[7] = (double)state.projectileY / 255.0;
    } else {
        f[6] = 0.0;
        f[7] = 1.0; 
    }

    f[8] = (double)state.temperature / 14.0;
    f[9] = (double)state.levelType / 3.0;

    // Dodge Room
    f[10] = (double)(state.cannonX - 4) / 16.0; 
    f[11] = (double)(20 - state.cannonX) / 16.0; 

    return f;
}

// --- Evaluation ---
double evaluate(NeuralNetwork& nn, ALEInterface& ale, Action* actions) {
    ale.reset_game();
    double total_score = 0;
    int prev_lives = 4;
    int frames_still = 0;
    int last_cannonX = -1;
    
    int frame_count = 0;
    const int MAX_FRAMES = 6000; // Prevent infinite loops

    while (!ale.game_over() && frame_count < MAX_FRAMES) {
        GameState state = RamExtractor::extract(ale);
        std::vector<double> inputs = extract_features(state);
        
        int action_idx = nn.predict(inputs);
        Action ale_action = actions[action_idx];

        double reward = ale.act(ale_action);
        
        // Fitness Function: Score + Heat Management
        total_score += reward;
        if (state.temperature > 10) total_score -= 1.0;
        
        // Update trackers
        if (state.lives < prev_lives) prev_lives = state.lives;
        last_cannonX = state.cannonX;
        
        frame_count++;
    }
    return total_score;
}

// --- Main GA Loop ---
int main(int argc, char** argv) {
    if (argc < 2) { 
        std::cerr << "Uso: ./level2 <rom_file> [load] [display]" << std::endl; 
        return 1; 
    }

    bool load_mode = false;
    bool display_mode = false;
    
    for(int i=2; i<argc; ++i) {
        std::string arg = argv[i];
        if (arg == "load") load_mode = true;
        if (arg == "display") display_mode = true;
    }

    ALEInterface ale;
    ale.setInt("random_seed", 123);
    ale.setBool("display_screen", display_mode); 
    ale.setBool("sound", display_mode);
    ale.setInt("frame_skip", 4);
    ale.loadROM(argv[1]);

    Action actions[] = { PLAYER_A_NOOP, PLAYER_A_UP, PLAYER_A_LEFT, PLAYER_A_RIGHT, PLAYER_A_RIGHTFIRE, PLAYER_A_LEFTFIRE };
    std::mt19937 rng(std::time(0));

    if (load_mode) {
        NeuralNetwork nn;
        nn.load_weights("level2.weights");
        std::cout << "=== PLAY MODE (Loaded GA Model) ===" << std::endl;
        
        for(int i=0; i<10; ++i) {
             double score = evaluate(nn, ale, actions);
             std::cout << "Game " << i+1 << ": Score " << score << std::endl;
        }
        return 0;
    }

    // 1. Initialize Population
    std::vector<NeuralNetwork> population(POPULATION_SIZE);
    for(auto& nn : population) nn.randomize(rng);

    std::cout << "=== LEVEL 2: GENETIC ALGORITHM ===" << std::endl;
    std::cout << "Pop: " << POPULATION_SIZE << " | Gen: " << GENERATIONS << std::endl;

    NeuralNetwork best_ever;
    double best_ever_score = -1e9;

    for (int gen = 0; gen < GENERATIONS; ++gen) {
        // 2. Evaluation
        std::vector<std::pair<double, int>> fitnesses;
        double gen_best_score = -1e9;
        
        for(int i=0; i<POPULATION_SIZE; ++i) {
            double score = evaluate(population[i], ale, actions);
            fitnesses.push_back({score, i});
            if(score > gen_best_score) gen_best_score = score;
        }

        // Sort by fitness (descending)
        std::sort(fitnesses.rbegin(), fitnesses.rend());

        std::cout << "Gen " << gen + 1 << " | Best Score: " << gen_best_score << std::endl;
        
        // Save best ever
        if (gen_best_score > best_ever_score) {
            best_ever_score = gen_best_score;
            best_ever = population[fitnesses[0].second];
        }

        // 3. Selection & Reproduction
        std::vector<NeuralNetwork> new_pop;
        
        // Elitism
        for(int i=0; i<ELITISM_COUNT; ++i) {
            new_pop.push_back(population[fitnesses[i].second]);
        }

        // Generate rest
        while(new_pop.size() < POPULATION_SIZE) {
            // Tournament Selection
            int p1_idx = std::uniform_int_distribution<int>(0, POPULATION_SIZE/2)(rng); // Pick from top half
            int p2_idx = std::uniform_int_distribution<int>(0, POPULATION_SIZE/2)(rng);
            
            const NeuralNetwork& p1 = population[fitnesses[p1_idx].second];
            const NeuralNetwork& p2 = population[fitnesses[p2_idx].second];
            
            NeuralNetwork child;
            
            // Crossover (Uniform) + Mutation
            for(int w=0; w<TOTAL_WEIGHTS; ++w) {
                // Crossover
                child.weights[w] = (std::uniform_real_distribution<double>(0,1)(rng) < 0.5) ? p1.weights[w] : p2.weights[w];
                
                // Mutation
                if (std::uniform_real_distribution<double>(0,1)(rng) < MUTATION_RATE) {
                    child.weights[w] += std::normal_distribution<double>(0, MUTATION_STRENGTH)(rng);
                }
            }
            new_pop.push_back(child);
        }
        population = new_pop;
    }
    
    // Save best model
    best_ever.save_weights("level2.weights");

    return 0;
}
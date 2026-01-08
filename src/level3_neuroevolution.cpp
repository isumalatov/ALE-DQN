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
const double MUTATION_WEIGHT_RATE = 0.10;
const double MUTATION_STRUCT_ADD_RATE = 0.05; // Chance to grow brain
const double MUTATION_STRUCT_DEL_RATE = 0.02; // Chance to shrink brain
const int ELITISM_COUNT = 4;

const int N_INPUT = 12;
const int N_OUTPUT = 6;

#include <fstream>

// --- Refactored Network for Easy Mutation ---
class DynamicNetwork {
public:
    int n_hidden;
    std::vector<std::vector<double>> w1; // [Input][Hidden]
    std::vector<double> b1;              // [Hidden]
    std::vector<std::vector<double>> w2; // [Hidden][Output]
    std::vector<double> b2;              // [Output]

    DynamicNetwork() {
        n_hidden = 4;
        w1.resize(N_INPUT, std::vector<double>(n_hidden));
        b1.resize(n_hidden);
        w2.resize(n_hidden, std::vector<double>(N_OUTPUT));
        b2.resize(N_OUTPUT);
    }
    
    void save_weights(const std::string& filename) {
        std::ofstream file(filename);
        if(file.is_open()) {
            file << n_hidden << "\n";
            for(const auto& row : w1) {
                for(double w : row) file << w << " ";
                file << "\n";
            }
            for(double b : b1) file << b << " ";
            file << "\n";
            for(const auto& row : w2) {
                for(double w : row) file << w << " ";
                file << "\n";
            }
            for(double b : b2) file << b << " ";
            file << "\n";
            file.close();
        }
    }

    void load_weights(const std::string& filename) {
        std::ifstream file(filename);
        if(file.is_open()) {
            file >> n_hidden;
            w1.assign(N_INPUT, std::vector<double>(n_hidden));
            b1.resize(n_hidden);
            w2.assign(n_hidden, std::vector<double>(N_OUTPUT));
            b2.resize(N_OUTPUT);
            for(auto& row : w1) for(double& w : row) file >> w;
            for(double& b : b1) file >> b;
            for(auto& row : w2) for(double& w : row) file >> w;
            for(double& b : b2) file >> b;
            file.close();
        }
    }

    void randomize(std::mt19937& rng) {
        std::normal_distribution<double> dist(0.0, 1.0);
        for(auto& row : w1) for(double& w : row) w = dist(rng);
        for(double& b : b1) b = 0.0;
        for(auto& row : w2) for(double& w : row) w = dist(rng);
        for(double& b : b2) b = 0.0;
    }

    void mutate_weights(std::mt19937& rng, double rate, double strength) {
        std::uniform_real_distribution<double> chance(0.0, 1.0);
        std::normal_distribution<double> change(0.0, strength);
        for(auto& row : w1) for(double& w : row) if(chance(rng) < rate) w += change(rng);
        for(double& b : b1) if(chance(rng) < rate) b += change(rng);
        for(auto& row : w2) for(double& w : row) if(chance(rng) < rate) w += change(rng);
        for(double& b : b2) if(chance(rng) < rate) b += change(rng);
    }

    void add_neuron(std::mt19937& rng) {
        std::normal_distribution<double> dist(0.0, 1.0);
        n_hidden++;
        for(auto& row : w1) row.push_back(dist(rng));
        b1.push_back(0.0);
        std::vector<double> new_row(N_OUTPUT);
        for(double& w : new_row) w = dist(rng);
        w2.push_back(new_row);
    }

    void remove_neuron(std::mt19937& rng) {
        if (n_hidden <= 1) return;
        int idx = std::uniform_int_distribution<int>(0, n_hidden - 1)(rng);
        for(auto& row : w1) row.erase(row.begin() + idx);
        b1.erase(b1.begin() + idx);
        w2.erase(w2.begin() + idx);
        n_hidden--;
    }

    int predict(const std::vector<double>& inputs) const {
        std::vector<double> h_out(n_hidden);
        for(int j=0; j<n_hidden; ++j) {
            double sum = b1[j];
            for(int i=0; i<N_INPUT; ++i) sum += inputs[i] * w1[i][j];
            h_out[j] = (sum > 0) ? sum : 0.0;
        }
        int best = 0;
        double max_val = -1e9;
        for(int k=0; k<N_OUTPUT; ++k) {
            double sum = b2[k];
            for(int j=0; j<n_hidden; ++j) sum += h_out[j] * w2[j][k];
            if(sum > max_val) { max_val = sum; best = k; }
        }
        return best;
    }
};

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
double evaluate(DynamicNetwork& nn, ALEInterface& ale, Action* actions) {
    ale.reset_game();
    double total_score = 0;
    int prev_lives = 4;
    int frame_count = 0;
    const int MAX_FRAMES = 6000;
    while (!ale.game_over() && frame_count < MAX_FRAMES) {
        GameState state = RamExtractor::extract(ale);
        std::vector<double> inputs = extract_features(state);
        int action_idx = nn.predict(inputs);
        double reward = ale.act(actions[action_idx]);
        total_score += reward;
        if (state.temperature > 10) total_score -= 1.0;

        if (state.lives < prev_lives) prev_lives = state.lives;
        frame_count++;
    }
    return total_score;
}

int main(int argc, char** argv) {
    if (argc < 2) return 1;
    bool load_mode = false, display_mode = false;
    for(int i=2; i<argc; ++i) {
        std::string arg = argv[i];
        if (arg == "load") load_mode = true;
        if (arg == "display") display_mode = true;
    }
    ALEInterface ale;
    ale.setBool("display_screen", display_mode); 
    ale.loadROM(argv[1]);
    Action actions[] = { PLAYER_A_NOOP, PLAYER_A_UP, PLAYER_A_LEFT, PLAYER_A_RIGHT, PLAYER_A_RIGHTFIRE, PLAYER_A_LEFTFIRE };
    std::mt19937 rng(std::time(0));
    if (load_mode) {
        DynamicNetwork nn; nn.load_weights("level3.weights");
        for(int i=0; i<10; ++i) std::cout << "Game " << i+1 << ": " << evaluate(nn, ale, actions) << std::endl;
        return 0;
    }
    std::vector<DynamicNetwork> population(POPULATION_SIZE);
    for(auto& nn : population) nn.randomize(rng);
    DynamicNetwork best_ever; double best_ever_score = -1e9;
    for (int gen = 0; gen < GENERATIONS; ++gen) {
        std::vector<std::pair<double, int>> fitnesses;
        double gen_best = -1e9;
        for(int i=0; i<POPULATION_SIZE; ++i) {
            double score = evaluate(population[i], ale, actions);
            fitnesses.push_back({score, i});
            if(score > gen_best) gen_best = score;
        }
        std::sort(fitnesses.rbegin(), fitnesses.rend());
        std::cout << "Gen " << gen + 1 << " | Best: " << gen_best << " | Size: " << population[fitnesses[0].second].n_hidden << std::endl;
        if (gen_best > best_ever_score) { best_ever_score = gen_best; best_ever = population[fitnesses[0].second]; }
        std::vector<DynamicNetwork> new_pop;
        for(int i=0; i<ELITISM_COUNT; ++i) new_pop.push_back(population[fitnesses[i].second]);
        while(new_pop.size() < POPULATION_SIZE) {
            int p_idx = std::uniform_int_distribution<int>(0, POPULATION_SIZE/2)(rng);
            DynamicNetwork child = population[fitnesses[p_idx].second];
            if (std::uniform_real_distribution<double>(0,1)(rng) < MUTATION_STRUCT_ADD_RATE) child.add_neuron(rng);
            else if (std::uniform_real_distribution<double>(0,1)(rng) < MUTATION_STRUCT_DEL_RATE) child.remove_neuron(rng);
            child.mutate_weights(rng, MUTATION_WEIGHT_RATE, 0.5);
            new_pop.push_back(child);
        }
        population = new_pop;
    }
    best_ever.save_weights("level3.weights");
    return 0;
}

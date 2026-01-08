#include <iostream>
#include <ale_interface.hpp>
#include "RamExtractor.hpp"

#ifdef __USE_SDL
  #include <SDL.h>
#endif

int main(int argc, char** argv) {
    if (argc < 2) {
        std::cerr << "Usage: " << argv[0] << " <rom_file>" << std::endl;
        return 1;
    }

    ALEInterface ale;

    // Get & Set the desired settings
    ale.setInt("random_seed", 123);
    
    // Check if we want display
    #ifdef __USE_SDL
    ale.setBool("display_screen", true);
    ale.setBool("sound", true);
    #else
    ale.setBool("display_screen", false);
    ale.setBool("sound", false);
    #endif

    // Load the ROM file
    ale.loadROM(argv[1]);

    // Get the vector of legal actions
    ActionVect legal_actions = ale.getLegalActionSet();

    std::cout << "Starting simulation..." << std::endl;
    std::cout << "Legal actions: " << legal_actions.size() << std::endl;

    // Game loop
    int frame = 0;
    while (!ale.game_over()) {
        Action action = PLAYER_A_NOOP;
        
        // Press FIRE to start the game (usually needed in Atari)
        if (frame < 20) {
            action = PLAYER_A_FIRE;
        }

        ale.act(action);

        GameState state = RamExtractor::extract(ale);
        if (frame % 10 == 0) { // Update display every 10 frames
            RamExtractor::printGameState(state);
        }
        frame++;
    }

    std::cout << std::endl << "Episode finished after " << frame << " frames." << std::endl;

    return 0;
}

#ifdef __INTELLISENSE__
#define __CUDACC__
#endif
#ifndef _WIN32
#define _fseeki64 fseeko
#define _ftelli64 ftello
#endif
#include <cuda_runtime.h>
#include <fstream>
#include <inttypes.h>
#include <iomanip>
#include <iostream>
#include <math.h>
#include <sstream>
#include <stdio.h>
#include <stdlib.h>
#include <string>
#include <unordered_map>
#include <vector>
#include <algorithm>
#include <chrono>

// ================================================================================================
// CONFIGURATION (.env) & FUNCTIONS FOR THE CLOUD / API
// ================================================================================================
struct CloudConfig {
    std::string api_url = "http://127.0.0.1:8000";
    std::string api_endpoint = "/api/resultados";
    std::string api_user = "";
    std::string api_password = "";
    std::string api_token = "";
};

static std::string trimEnvValue(const std::string& s) {
    size_t start = s.find_first_not_of(" \t\r\n");
    if (start == std::string::npos) return "";
    size_t end = s.find_last_not_of(" \t\r\n");
    std::string out = s.substr(start, end - start + 1);
    if (out.size() >= 2 && ((out.front() == '"' && out.back() == '"') || (out.front() == '\'' && out.back() == '\''))) {
        out = out.substr(1, out.size() - 2);
    }
    return out;
}

static CloudConfig loadCloudConfig(const std::string& env_path = ".env") {
    CloudConfig cfg;
    std::unordered_map<std::string, std::string> env_map;

    std::ifstream file(env_path);
    if (file.is_open()) {
        std::string line;
        while (std::getline(file, line)) {
            std::string cleaned = trimEnvValue(line);
            if (cleaned.empty() || cleaned[0] == '#') continue;
            size_t eq = cleaned.find('=');
            if (eq == std::string::npos) continue;
            std::string key = trimEnvValue(cleaned.substr(0, eq));
            std::string val = trimEnvValue(cleaned.substr(eq + 1));
            env_map[key] = val;
        }
    }

    auto getVal = [&](const char* key, const std::string& def) -> std::string {
        const char* sys_val = std::getenv(key);
        if (sys_val && sys_val[0] != '\0') return std::string(sys_val);
        auto it = env_map.find(key);
        if (it != env_map.end() && !it->second.empty()) return it->second;
        return def;
    };

    cfg.api_url = getVal("API_URL", cfg.api_url);
    cfg.api_endpoint = getVal("API_ENDPOINT", cfg.api_endpoint);
    cfg.api_user = getVal("API_USER", "");
    cfg.api_password = getVal("API_PASSWORD", "");
    cfg.api_token = getVal("API_TOKEN", "");
    return cfg;
}

static std::string buildTargetUrl(const CloudConfig& cfg) {
    std::string base = cfg.api_url;
    std::string ep = cfg.api_endpoint;
    while (!base.empty() && base.back() == '/') base.pop_back();
    if (!ep.empty() && ep.front() != '/') ep = "/" + ep;
    return base + ep;
}

int askToSaveToCloud(char* user) {
    // Options menu for the user of the program
    char answer;
    printf("\n========================================\n");
    printf("Do you want to send this phase's data to the API? (y/n): ");
    std::cin >> answer;

    if (answer == 'y' || answer == 'Y') {
        CloudConfig cfg = loadCloudConfig();
        if (!cfg.api_user.empty()) {
            snprintf(user, 50, "%s", cfg.api_user.c_str());
            printf("Using API_USER from .env: %s\n", user);
        } else {
            printf("Enter a user name (no spaces): ");
            std::cin >> user;
        }

        int limit;
        printf("How many result rows do you want to store? (Enter a number, or 0 to send the maximum allowed): ");
        std::cin >> limit;

        printf("\nConnecting to %s and sending data...\n", buildTargetUrl(cfg).c_str());
        // Windows cmd crashes if the curl command is too long. We limit it to 100 elements max, to be safe.
        return (limit <= 0 || limit > 100) ? 100 : limit;
    }
    printf("Data not saved. Continuing execution...\n");
    printf("========================================\n\n");
    return -1;
}

// Function to send the data to the configured API (local or remote via .env):
void sendDataToCloud(const char* user, const char* phase_name, const char* parameters, const char* results) {
    CloudConfig cfg = loadCloudConfig();
    std::string target_url = buildTargetUrl(cfg);

    std::string auth_flags = "";
    if (!cfg.api_token.empty()) {
        auth_flags = "-H \"Authorization: Bearer " + cfg.api_token + "\" ";
    } else if (!cfg.api_user.empty() && !cfg.api_password.empty()) {
        auth_flags = "-u \"" + cfg.api_user + ":" + cfg.api_password + "\" ";
    }

    char command[8100];
    snprintf(command, sizeof(command),
        "curl -sf -X POST %s"
        "-H \"Content-Type: application/json\" "
        "-d \"{\\\"usuario\\\": \\\"%s\\\", \\\"fase\\\": \\\"%s\\\", \\\"parametros\\\": \\\"%s\\\", \\\"resultados\\\": \\\"%s\\\"}\" "
        "\"%s\"",
        auth_flags.c_str(),
        user, phase_name, parameters, results,
        target_url.c_str());

    int network_result = system(command);

    if (network_result == 0) {
        printf("Data sent successfully to %s!\n", target_url.c_str());
    }
    else {
        printf("There was an error trying to send the data to %s. Check .env and the connection.\n", target_url.c_str());
    }
    printf("========================================\n\n");
}
// ================================================================================================

#define PATH_SIZE 512
// We define a structure to store all the pointers and work with them
// more comfortably
struct FlightData {
    int size;
    // These are the numeric columns of the table
    int* id;
    int* flight_num;
    float* airline_id;
    float* dep_time;
    float* dep_delay;
    float* origin_seq_id;
    float* dest_seq_id;
    float* arr_time;
    float* arr_delay;
    float* weather_delay;
    // And these are the char ones, which we made fixed-size
    // to avoid problems
    char(*origin_airport)[4];
    char(*fl_date)[8];
    char(*dest_airport)[4];
    char(*tail_num)[8];
};

// Check function to see that the table data has been loaded
// correctly
__global__ void checkDataKernel(FlightData fd, int num_rows) {
    // We compute the global index of the thread, as always:
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    // We only print if the thread is inside the received range and the real size
    // of the table
    if (tid < num_rows && tid < fd.size) {
        printf("GPU Row %d | ID: %d | Flight: %d | Origin: %s | Destination: %s | "
            "Departure Delay: %.2f\n",
            tid, fd.id[tid], fd.flight_num[tid], fd.origin_airport[tid],
            fd.dest_airport[tid], fd.dep_delay[tid]);
    }
}

// Host function to launch the check kernel.
void checkGPUMemory(FlightData fd) {
    int rows_to_print = 700;
    // We use 100 for testing

    printf("\n----Checking data from the GPU----\n");
    // We launch the kernel
    checkDataKernel <<<1, rows_to_print >>> (fd, rows_to_print);
    // and we synchronize:
    cudaDeviceSynchronize();
    printf("----End of the check----\n\n");
}

// This function just allocates the space for the whole table
FlightData allocateFlightDataOnGPU(int N) {
    FlightData fd;
    // We compute the size; depending on it, more or less space
    // is allocated
    fd.size = N;
    // And we allocate each column:
    cudaMalloc(&fd.id, N * sizeof(int));
    cudaMalloc(&fd.flight_num, N * sizeof(int));
    cudaMalloc(&fd.airline_id, N * sizeof(float));
    cudaMalloc(&fd.dep_time, N * sizeof(float));
    cudaMalloc(&fd.dep_delay, N * sizeof(float));
    cudaMalloc(&fd.origin_seq_id, N * sizeof(float));
    cudaMalloc(&fd.dest_seq_id, N * sizeof(float));
    cudaMalloc(&fd.arr_time, N * sizeof(float));
    cudaMalloc(&fd.arr_delay, N * sizeof(float));
    cudaMalloc(&fd.weather_delay, N * sizeof(float));
    cudaMalloc(&fd.origin_airport, N * sizeof(char[4]));
    cudaMalloc(&fd.dest_airport, N * sizeof(char[4]));
    cudaMalloc(&fd.fl_date, N * sizeof(char[8]));
    cudaMalloc(&fd.tail_num, N * sizeof(char[8]));
    // We return the location (the pointer that points to where we stored it)
    return fd;
}




// A cell is empty if right where it starts there is already a comma or an end of line.
static inline bool isCellEmpty(const char* p) {
    return *p == ',' || *p == '\n' || *p == '\r' || *p == '\0';
}

// Moves the pointer to just after the next comma (or to the end of the line, without passing it).
static inline void skipCell(const char*& p) {
    while (*p != ',' && *p != '\n' && *p != '\r' && *p != '\0')
        p++;
    if (*p == ',')
        p++; // we place ourselves at the start of the next cell
}

// Converts to a number the text that starts at p (CSV format: [-]123.456, no exponent)
// and leaves p right after the number.
static inline double parseNumber(const char*& p) {
    const char* begin = p;
    bool negative = false;
    if (*p == '-') { negative = true; p++; }
    else if (*p == '+') { p++; }
    // Integer part: we accumulate digit by digit
    double v = 0.0;
    while (*p >= '0' && *p <= '9') {
        v = v * 10.0 + (*p - '0');
        p++;
    }
    // Decimal part: each digit is worth 10 times less than the previous one
    if (*p == '.') {
        p++;
        double scale = 0.1;
        while (*p >= '0' && *p <= '9') {
            v += (*p - '0') * scale;
            scale *= 0.1;
            p++;
        }
    }
    // Unusual case (exponent, "nan", etc.): we let the standard function handle it
    if (*p != ',' && *p != '\n' && *p != '\r' && *p != '\0') {
        char* numEnd;
        double r = strtod(begin, &numEnd);
        p = numEnd;
        return r;
    }
    return negative ? -v : v;
}

// Reads a float from the current cell (NAN if it's empty) and moves to the next cell.
// Replaces: (cell = get_cell()).empty() ? NAN : std::stof(cell);
static inline float readFloat(const char*& p) {
    float v = NAN;
    if (!isCellEmpty(p))
        v = (float)parseNumber(p); // reads directly from the buffer, without creating any std::string
    skipCell(p);
    return v;
}

// Reads an integer from the current cell (0 if it's empty) and moves to the next cell.
// Like std::stoi, if the value is "1587.0" it keeps 1587 (it stops at the '.').
// Replaces: (cell = get_cell()).empty() ? 0 : std::stoi(cell);
static inline int readInt(const char*& p) {
    int v = 0;
    if (!isCellEmpty(p))
        v = (int)parseNumber(p); // the cast to int truncates the decimal part, like stoi
    skipCell(p);
    return v;
}

// Copies the text of the current cell into 'destination' (at most max_len-1 characters + '\0'),
// or "NaN" if it's empty, and moves to the next cell. It truncates the same way snprintf did.
// Replaces: std::string x = get_cell(); snprintf(destination, max_len, "%s", ...);
static inline void readText(const char*& p, char* destination, int max_len) {
    if (isCellEmpty(p)) {
        snprintf(destination, max_len, "%s", "NaN");
    }
    else {
        int k = 0;
        while (!isCellEmpty(p + k) && k < max_len - 1) {
            destination[k] = p[k];
            k++;
        }
        destination[k] = '\0';
    }
    skipCell(p);
}

// Moves to the next line (skips whatever is left of the current one and the "\r\n" or "\n").
static inline void nextLine(const char*& p) {
    while (*p != '\n' && *p != '\0')
        p++;
    if (*p == '\n')
        p++;
}

// Function to load the CSV data (the table) to the GPU
// [FAST LOADING CHANGE] NEW VERSION
FlightData loadCSVDirectToGPU(const std::string& filename) {
    // [FAST LOADING CHANGE] We measure the time to see which part takes longest
    auto t0 = std::chrono::high_resolution_clock::now();

    // [FAST LOADING CHANGE] We open in binary mode and read the WHOLE file at once
    // into a RAM buffer (~500 MB). A single large read is much, much faster than
    // millions of std::getline calls.
    FILE* f = fopen(filename.c_str(), "rb");
    if (!f)
        throw std::runtime_error("Could not open the CSV");
    _fseeki64(f, 0, SEEK_END);              // we go to the end to know the size
    long long fileSize = _ftelli64(f);    // (64-bit version, in case it's over 2 GB)
    _fseeki64(f, 0, SEEK_SET);              // and we go back to the beginning
    std::vector<char> buffer((size_t)fileSize + 1);
    size_t bytesRead = fread(buffer.data(), 1, (size_t)fileSize, f);
    fclose(f);
    buffer[bytesRead] = '\0'; // we end with '\0' so that strtod never reads outside the buffer
    auto tRead = std::chrono::high_resolution_clock::now();

    const char* p = buffer.data();
    const char* bufferEnd = buffer.data() + bytesRead;

    // [FAST LOADING CHANGE] We count the lines over the buffer (counting '\n' in memory is
    // instant) instead of going through the whole file again with getline.
    long long newlines = std::count(p, bufferEnd, '\n');
    // If the last line doesn't end in '\n', it also counts as a line
    if (bytesRead > 0 && buffer[bytesRead - 1] != '\n')
        newlines++;
    // We subtract 1 for the header
    int N = (int)(newlines - 1);
    if (N < 0)
        N = 0;

    // We first store in RAM so we can load everything afterwards (same as before):
    std::vector<int> id_h(N), flight_num_h(N);
    std::vector<float> airline_id_h(N), dep_time_h(N), dep_delay_h(N),
        origin_seq_id_h(N), dest_seq_id_h(N), arr_time_h(N), arr_delay_h(N),
        weather_delay_h(N);
    std::vector<char> fl_date_h(N * 8), tail_num_h(N * 8),
        origin_airport_h(N * 4), dest_airport_h(N * 4);

    // We skip the header
    nextLine(p);

    int i = 0;
    // We go through the whole table row by row, now moving a pointer over the buffer
    while (p < bufferEnd && i < N) {
        // [FAST LOADING CHANGE] We skip empty lines (e.g. an extra "\n" at the end of the file)
        if (*p == '\n' || *p == '\r') {
            nextLine(p);
            continue;
        }
        // Same column order as before:
        id_h[i] = readInt(p);                                  // id
        readText(p, &fl_date_h[i * 8], 8);                    // date
        airline_id_h[i] = readFloat(p);                        // airline_id
        readText(p, &tail_num_h[i * 8], 8);                   // tail
        flight_num_h[i] = readInt(p);                          // flight_num
        origin_seq_id_h[i] = readFloat(p);                     // origin_seq_id
        readText(p, &origin_airport_h[i * 4], 4);             // origin
        dest_seq_id_h[i] = readFloat(p);                       // dest_seq_id
        readText(p, &dest_airport_h[i * 4], 4);               // dest
        dep_time_h[i] = readFloat(p);                          // dep_time
        dep_delay_h[i] = readFloat(p);                         // dep_delay
        arr_time_h[i] = readFloat(p);                          // arr_time
        arr_delay_h[i] = readFloat(p);                         // arr_delay
        weather_delay_h[i] = readFloat(p);                     // weather_delay

        nextLine(p);
        i++;
    }
    // [FAST LOADING CHANGE] If there were empty lines, the real number of rows is i
    N = i;

    auto t1 = std::chrono::high_resolution_clock::now();

    // [FAST LOADING CHANGE] The program's first CUDA call starts the GPU "context"
    // (loading the driver, etc.), which takes quite a while. We force it here with cudaFree(0) to measure it
    // separately, so that the data copy doesn't look slow.
    cudaFree(0);
    auto tContext = std::chrono::high_resolution_clock::now();

    // We use the external function we made earlier to allocate the space on the
    // GPU
    FlightData fd = allocateFlightDataOnGPU(N);
    // We pass complete vectors (which correspond to columns) directly to the
    // GPU, 1 per attribute:
    cudaMemcpy(fd.id, id_h.data(), N * sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(fd.flight_num, flight_num_h.data(), N * sizeof(int),
        cudaMemcpyHostToDevice);
    cudaMemcpy(fd.airline_id, airline_id_h.data(), N * sizeof(float),
        cudaMemcpyHostToDevice);
    cudaMemcpy(fd.dep_time, dep_time_h.data(), N * sizeof(float),
        cudaMemcpyHostToDevice);
    cudaMemcpy(fd.dep_delay, dep_delay_h.data(), N * sizeof(float),
        cudaMemcpyHostToDevice);
    cudaMemcpy(fd.origin_seq_id, origin_seq_id_h.data(), N * sizeof(float),
        cudaMemcpyHostToDevice);
    cudaMemcpy(fd.dest_seq_id, dest_seq_id_h.data(), N * sizeof(float),
        cudaMemcpyHostToDevice);
    cudaMemcpy(fd.arr_time, arr_time_h.data(), N * sizeof(float),
        cudaMemcpyHostToDevice);
    cudaMemcpy(fd.arr_delay, arr_delay_h.data(), N * sizeof(float),
        cudaMemcpyHostToDevice);
    cudaMemcpy(fd.weather_delay, weather_delay_h.data(), N * sizeof(float),
        cudaMemcpyHostToDevice);
    cudaMemcpy(fd.fl_date, fl_date_h.data(), N * 8 * sizeof(char),
        cudaMemcpyHostToDevice);
    cudaMemcpy(fd.tail_num, tail_num_h.data(), N * 8 * sizeof(char),
        cudaMemcpyHostToDevice);
    cudaMemcpy(fd.origin_airport, origin_airport_h.data(), N * 4 * sizeof(char),
        cudaMemcpyHostToDevice);
    cudaMemcpy(fd.dest_airport, dest_airport_h.data(), N * 4 * sizeof(char),
        cudaMemcpyHostToDevice);

    // [FAST LOADING CHANGE] We show how long each part took: you'll see that almost all the
    // time is reading/parsing on the CPU, and that the copy to the GPU is very fast.
    auto t2 = std::chrono::high_resolution_clock::now();
    auto ms = [](auto a, auto b) { return std::chrono::duration<double, std::milli>(b - a).count(); };
    printf("Rows loaded: %d\n", N);
    printf("  File read (disk):            %.1f ms\n", ms(t0, tRead));
    printf("  Parsing on CPU:               %.1f ms\n", ms(tRead, t1));
    printf("  CUDA startup (1st time):      %.1f ms\n", ms(t1, tContext));
    printf("  Allocation + copy to GPU:     %.1f ms\n", ms(tContext, t2));

    // and we return the already filled structure
    return fd;
}

// This function is only used to read partially, and check (we used it for debugging)
std::vector<std::vector<std::string>>
readCSVPartial(const std::string& filename,
    // -1 to read everything
    int maxLines = -1
) {
    std::vector<std::vector<std::string>> data;
    std::ifstream file(filename);
    // Check
    if (!file.is_open()) {
        std::cerr << "Could not open the file: " << filename << std::endl;
        return data;
    }

    std::string line;
    //we set it to zero to start
    int count = 0;
    //We read line by line
    while (std::getline(file, line)) {
        std::vector<std::string> row;
        std::stringstream ss(line);
        std::string cell;

        while (std::getline(ss, cell, ',')) {
            row.push_back(cell);
        }

        data.push_back(row);
        //We add 1 to the count
        count++;
        if (maxLines > 0 && count >= maxLines)
            break;
    }
    //We return the final value
    return data;
}

// Function to select the path at runtime
void select_path(char* path) {
    std::cout << "Enter the path to the dataset:\n\t(press `Enter` to use the "
        "default path "
        << path << ")\n> ";

    std::string input;
    std::getline(std::cin, input);

    // If ENTER is pressed, we don't change anything
    if (input.empty()) {
        return;
    }

    // We copy the new path in case one was entered
    strncpy(path, input.c_str(), PATH_SIZE);
    path[PATH_SIZE - 1] = '\0'; // ensure termination

    std::cout << "\n\n\n\n\n";
}

//Function we used to show the first values and handle the NaNs and the data reading
void first_values(char* path, int value) {
    auto data = readCSVPartial(path, value);
    for (int i = 0; i < std::min((int)data.size(), value); i++) {
        const auto& row = data[i];
        for (const auto& cell : row) {
            std::cout << cell << "\t";
        }

        std::cout << "\n";
    }
}

//---------------------------------------------------------------------PHASE 01 Departure delays//------------------------------------------------------------------------
// The kernel
__global__ void showDepartureDelaysKernel(float* dep_delay, int size,
    int threshold) {
    // The id of the current thread, as always
    int id = blockIdx.x * blockDim.x + threadIdx.x;
    // Check that we are inside the list
    if (id < size) {
        // We take the departure delay value at the id's position:
        float delay = dep_delay[id];
        // and we check that it isn't null:
        if (isnan(delay))
            return;
        // If it's negative, it must be <=, and if it's positive, greater than or equal, and we show it
        // on screen as requested.
        if (threshold >= 0 && delay >= threshold) {
            printf("Thread %d | Delay of: %.0f minutes\n", id, delay);
        }
        else if (threshold < 0 && delay <= threshold) {
            printf("Thread %d | Early by: %.0f minutes\n", id, delay);
        }
    }
}
// The host function
void showDepartureDelaysCPU(FlightData fd) {
    // We check that we have the data loaded:
    if (fd.size == 0 || fd.dep_delay == nullptr) {
        printf("Error: There is no data loaded on the GPU. Run option 3 "
            "first.\n");
        return;
    }
    // We ask the user for the threshold in the console:
    int threshold;
    printf("\n--- Phase 01: Departure Delay Analysis ---\n");
    printf("Enter the threshold in minutes (e.g. 1440 for delays > 24h, or -15 "
        "for early departures): ");
    std::cin >> threshold;
    // We adjust specifically to the current hardware (the GPU)
    int deviceId;
    cudaGetDevice(&deviceId);
    cudaDeviceProp deviceProp;
    cudaGetDeviceProperties(&deviceProp, deviceId);
    int threadsPerBlock = deviceProp.maxThreadsPerBlock;
    // And the number of blocks, as always:
    int blockCount = (fd.size + threadsPerBlock - 1) / threadsPerBlock;
    // Now all that's left is to launch the kernel and synchronize the threads:
    showDepartureDelaysKernel <<<blockCount, threadsPerBlock >>> (fd.dep_delay, fd.size,
        threshold);
    cudaDeviceSynchronize();

    // New part to send the data to the cloud
    char user[50];
    int limit = askToSaveToCloud(user);
    if (limit != -1) {
        char param_str[100];
        sprintf(param_str, "Threshold: %d min", threshold);
        // And here we send the data to the cloud
        sendDataToCloud(user, "1", param_str, "Execution completed successfully");
    }
}
//---------------------------------------------------------------------------------------------------------------------------------------------------------------------------

//---------------------------------------------------------PHASE 02. Arrival delays-----------------------------------------------------------------------------------
__constant__ int threshold_constant;
// Kernel for Phase 02: detection of arrival delays
__global__ void showArrivalDelaysKernel(float* arr_delay, char(*tail_num)[8],
    int size, int* counter_d,
    float* delays_result_d,
    char(*tail_nums_result_d)[8]) {
    // We get the id of the current thread
    int id = blockIdx.x * blockDim.x + threadIdx.x;
    // We check that it's within the limit:
    if (id < size) {
        // We get the current delay and check that it isn't null:
        float delay = arr_delay[id];
        if (isnan(delay))
            return;
        // If negative it must be earlier, and if positive it must be later
        if ((threshold_constant >= 0 && delay >= threshold_constant) ||
            (threshold_constant < 0 && delay <= threshold_constant)) {
            // we show the information of the flight that met the threshold
            printf("Thread: %d | Tail number: %s | Arrival Delay: %.0f min\n", id,
                tail_num[id], delay);
            // We take advantage of the fact that, when adding with the atomic, it returns the value that
            // was there before adding
            int current = atomicAdd(counter_d, 1);
            // We store into the 2 arrays:
            // The delay, and the full tail number of the flight
            delays_result_d[current] = delay;
            for (int i = 0; i < 8; i++) {
                tail_nums_result_d[current][i] = tail_num[id][i];
            }
        }
    }
}
// Host function
void showArrivalDelaysCPU(FlightData fd) {
    // Check that we have the data loaded:
    if (fd.size == 0 || fd.arr_delay == nullptr) {
        printf("Error: There is no data loaded on the GPU. Run option 3 "
            "first.\n");
        return;
    }
    // We ask the user for the threshold, to use it later
    int threshold_host;
    printf("\n--- Phase 02: Arrival Delay Analysis ---\n");
    printf("Enter the threshold in minutes (e.g. positive for delay, negative "
        "for early arrival): ");
    std::cin >> threshold_host;
    // Since it's used as __constant__, we must pass it using cudaMemcpyToSymbol,
    // as in the lab sessions.
    cudaMemcpyToSymbol(threshold_constant, &threshold_host, sizeof(int));
    // Variables we need
    int* counter_d;
    int initial_counter = 0;
    float* delays_result_d;
    char(*tail_nums_result_d)[8];
    // We allocate the counter and initialize it to 0
    cudaMalloc(&counter_d, sizeof(int));
    cudaMemcpy(counter_d, &initial_counter, sizeof(int),
        cudaMemcpyHostToDevice);
    // For the worst case, all of them match, so we allocate char[8],
    // although maybe not all tail numbers will have the 8 chars
    cudaMalloc(&delays_result_d, fd.size * sizeof(float));
    cudaMalloc(&tail_nums_result_d, fd.size * sizeof(char[8]));
    // We adjust specifically to the current hardware (the GPU)
    int deviceId;
    cudaGetDevice(&deviceId);
    cudaDeviceProp deviceProp;
    cudaGetDeviceProperties(&deviceProp, deviceId);
    // and we compute the number of blocks and threads per block, as always:
    int threadsPerBlock = deviceProp.maxThreadsPerBlock;
    int blockCount = (fd.size + threadsPerBlock - 1) / threadsPerBlock;
    // we launch the kernel
    showArrivalDelaysKernel <<<blockCount, threadsPerBlock >>> (
        fd.arr_delay, fd.tail_num, fd.size, counter_d, delays_result_d,
        tail_nums_result_d);
    // And we synchronize the threads
    cudaDeviceSynchronize();

    // We store in memory the results we got (the value and the 2 lists)
    int counter_h = 0;
    cudaMemcpy(&counter_h, counter_d, sizeof(int), cudaMemcpyDeviceToHost);
    // we use the value obtained from counter_d to create the result arrays
    // on the host
    float* delays_result_h = new float[counter_h];
    char(*tail_nums_result_h)[8] = new char[counter_h][8];
    cudaMemcpy(delays_result_h, delays_result_d,
        counter_h * sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(tail_nums_result_h, tail_nums_result_d,
        counter_h * 8 * sizeof(char), cudaMemcpyDeviceToHost);
    // We can do this to see what has come back to the CPU
    printf("We got %d planes in total.\n", counter_h);

    // Part that sends the data to the cloud server
    char user[50];
    int limit = askToSaveToCloud(user);

    if (limit != -1) {
        char param_str[100];
        // With sprintf() we get everything ready
        sprintf(param_str, "Threshold: %d min, Found: %d", threshold_host, counter_h);

        int send_limit = std::min(counter_h, limit);
        char* res_str_list = (char*)malloc((send_limit * 80 + 50) * sizeof(char));
        strcpy(res_str_list, "");

        for (int i = 0; i < send_limit; i++) {
            char plane_tmp[80];
            // Here we prepare the info for the web
            // we use %.8s here so we don't read garbage memory and break the Windows JSON
            sprintf(plane_tmp, "%.8s: %.0f min", tail_nums_result_h[i], delays_result_h[i]);
            strcat(res_str_list, plane_tmp);
            if (i < send_limit - 1) strcat(res_str_list, "##");
        }
        if (send_limit == 0) strcpy(res_str_list, "No plane meets the threshold");

        // Finally we run the function that sends the data to the cloud
        sendDataToCloud(user, "2", param_str, res_str_list);
        free(res_str_list);
    }

    // And finally we free the GPU memory
    cudaFree(counter_d);
    cudaFree(delays_result_d);
    cudaFree(tail_nums_result_d);
    delete[] delays_result_h;
    delete[] tail_nums_result_h;
}
//---------------------------------------------------------------------------------------------------------------------------------------------------------------------------

//---------------------------------------------------------PHASE 03. Maximum and minimum-----------------------------------------------------------------------------------
// First version of the computeMaxMin kernel
__global__ void MaxMinSimple(int* column, int size, int maxMin,
    int* value) {
    // The id, as always
    int id = threadIdx.x + blockDim.x * blockIdx.x;
    if (id >= size) {
        return;
    }
    //We compute the maximum or minimum depending on the case
    if (maxMin) {
        atomicMax(value, (int)column[id]);
    }
    else {
        atomicMin(value, (int)column[id]);
    }
}
// Second version of the computeMaxMin kernel
__global__ void MaxMinBasic(int* column, int maxMin, int* value,
    int size) {
    // The data is stored in shared memory
    extern __shared__ int sdata[];
    int id = (threadIdx.x + blockIdx.x * blockDim.x);
    if (id < size) {
        sdata[threadIdx.x] = (int)column[id];
    }
    else {
        sdata[threadIdx.x] = maxMin ? INT_MIN : INT_MAX;
    }
    // We synchronize, to avoid errors
    __syncthreads();
    // The data is loaded from shared memory
    if (id < size) {
        int a = sdata[threadIdx.x];
        int b = (threadIdx.x > 0) ? sdata[threadIdx.x - 1] : a;
        int c = (threadIdx.x < blockDim.x - 1) ? sdata[threadIdx.x + 1] : a;
        // The maximum is computed and stored
        if (maxMin) {
            atomicMax(value, max(a, max(b, c)));
        }
        // or the minimum
        else {
            atomicMin(value, min(a, min(b, c)));
        }
    }
}

// Third version of the computeMaxMin kernel
__global__ void MaxMinFast(int* column, int maxMin, int* value,
    int size) {
    // id, as always
    int id = (threadIdx.x + blockIdx.x * blockDim.x) * 3;
    if (id >= size) {
        return;
    }
    int a = column[id];
    int b = (id + 1 < size) ?
        column[id + 1] : a;
    int c = (id + 2 < size) ? column[id + 2] : b;
    // We compute and store the maximum or the minimum, depending
    if (maxMin) {
        // Here we compute the maximum or minimum depending on whether we're in global memory or in registers
        atomicMax(value, max(a, max(b, c)));
    }
    else {
        atomicMin(value, min(a, min(b, c)));
    }
}

// Fourth version of the MaxMin kernel
__global__ void MaxMinIntermediate(int* column, int maxMin, int size,
    int* value) {

    extern __shared__ int s[];
    int gid = blockIdx.x * blockDim.x + threadIdx.x;
    int group = gid / 2;
    // every 2 threads form a group
    int start = gid * 3;
    // first element of the group

    // If this group has no data, we exit
    if (start >= size)
        return;
    // Each thread processes 3 elements (without reading out of range)
    int a = column[start];
    int b = (start + 1 < size) ? column[start + 1] : a;
    int c = (start + 2 < size) ? column[start + 2] : b;

    int m = maxMin ?
        max(max(a, b), c) : min(min(a, b), c);

    s[threadIdx.x] = m;
    __syncthreads();
    // Combining, depending on whether it's even or odd
    if (gid % 2 == 0) {

        if (start + 3 < size) {
            // Here we also compute using atomicMax or max, depending on the type of memory
            int m2 = s[threadIdx.x + 1];
            if (maxMin) {
                int final = max(m, m2);
                atomicMax(value, final);
            }
            else {
                int final = min(m, m2);
                atomicMin(value, final);
            }
        }
        else {
            if (maxMin) {
                atomicMax(value, m);
            }
            else {
                atomicMin(value, m);
            }
        }
    }
}

// Reduction function following the pdf attached to the lab assignment, applying the "6" version mentioned in that pdf
template <unsigned int blockSize>
__device__ void warpReduce6(volatile int* sdata, int tid, int minMax) {

    if (minMax) {
        if (blockSize >= 64)
            sdata[tid] = max(sdata[tid], sdata[tid + 32]);
        if (blockSize >= 32)
            sdata[tid] = max(sdata[tid], sdata[tid + 16]);
        if (blockSize >= 16)
            sdata[tid] = max(sdata[tid], sdata[tid + 8]);
        if (blockSize >= 8)
            sdata[tid] = max(sdata[tid], sdata[tid + 4]);
        if (blockSize >= 4)
            sdata[tid] = max(sdata[tid], sdata[tid + 2]);
        if (blockSize >= 2)
            sdata[tid] = max(sdata[tid], sdata[tid + 1]);
    }
    else {
        if (blockSize >= 64)
            sdata[tid] = min(sdata[tid], sdata[tid + 32]);
        if (blockSize >= 32)
            sdata[tid] = min(sdata[tid], sdata[tid + 16]);
        if (blockSize >= 16)
            sdata[tid] = min(sdata[tid], sdata[tid + 8]);
        if (blockSize >= 8)
            sdata[tid] = min(sdata[tid], sdata[tid + 4]);
        if (blockSize >= 4)
            sdata[tid] = min(sdata[tid], sdata[tid + 2]);
        if (blockSize >= 2)
            sdata[tid] = min(sdata[tid], sdata[tid + 1]);
    }
}

// Function also taken from the system explained in the pdf of the project assignment.
template <unsigned int blockSize>
__global__ void reduce6(int* g_odata, int* g_idata, int n, int minMax) {
    extern __shared__ int sdata[];
    unsigned int tid = threadIdx.x;
    unsigned int i = blockIdx.x * (blockDim.x * 2) + tid;
    unsigned int gridSize = blockSize * 2 * gridDim.x;

    // We initialize with the lowest possible value
    sdata[tid] = minMax ?
        INT_MIN : INT_MAX;

    // Load data and take the maximum
    if (minMax) {
        while (i < n) {
            int a = g_idata[i];
            int b = (i + blockDim.x < n) ? (int)g_idata[i + blockDim.x] : INT_MIN;
            sdata[tid] = max(sdata[tid], max(a, b));
            i += gridSize;
        }
        __syncthreads();
        // Reduction in shared memory
        if (blockSize >= 1024) {
            if (tid < 512)
                sdata[tid] = max(sdata[tid], sdata[tid + 512]);
            __syncthreads();
        }
        if (blockSize >= 512) {
            if (tid < 256)
                sdata[tid] = max(sdata[tid], sdata[tid + 256]);
            __syncthreads();
        }
        if (blockSize >= 256) {
            if (tid < 128)
                sdata[tid] = max(sdata[tid], sdata[tid + 128]);
            __syncthreads();
        }
        if (blockSize >= 128) {
            if (tid < 64)
                sdata[tid] = max(sdata[tid], sdata[tid + 64]);
            __syncthreads();
        }

        // last 32 threads: warp reduce
        if (tid < 32)
            warpReduce6<blockSize>(sdata, tid, 1);
    }
    else {
        while (i < n) {
            int a = g_idata[i];
            int b = (i + blockDim.x < n) ? g_idata[i + blockDim.x] : INT_MAX;
            sdata[tid] = min(sdata[tid], min(a, b));
            i += gridSize;
        }
        __syncthreads();
        // Reduction in shared memory
        if (blockSize >= 1024) {
            if (tid < 512)
                sdata[tid] = min(sdata[tid], sdata[tid + 512]);
            __syncthreads();
        }
        if (blockSize >= 512) {
            if (tid < 256)
                sdata[tid] = min(sdata[tid], sdata[tid + 256]);
            __syncthreads();
        }
        if (blockSize >= 256) {
            if (tid < 128)
                sdata[tid] = min(sdata[tid], sdata[tid + 128]);
            __syncthreads();
        }
        if (blockSize >= 128) {
            if (tid < 64)
                sdata[tid] = min(sdata[tid], sdata[tid + 64]);
            __syncthreads();
        }

        // last 32 threads: warp reduce
        if (tid < 32)
            warpReduce6<blockSize>(sdata, tid, 0);
    }
    // Store the final result
    if (tid == 0)
        g_odata[blockIdx.x] = sdata[0];
}

// This function just casts from one type to the other; it's very basic
__global__ void convertFloatToInt(const float* in, int* out, int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        out[idx] = (int)in[idx];
        // cast
    }
}

int computeMaxMin(FlightData fd, int maxMin, int variant) {
    /*
     * Computes the maximum or minimum of a column: if minmax = 0 the minimum is chosen
  and if it is 1, the maximum
     * while the variant lets you select the way to obtain it
     *
     * Page 8 of 12 Advanced Programming Paradigms – PL1 Note: The values
  of the columns are encoded as decimal values.
  For this phase,
  consider the decimal value as an integer, truncating the decimal part of the value.
  * That is, 7.3 is 7; 6.9 is 6 and 4.5 is 4
      */

      // We get the properties of the hardware that is running at runtime
    int deviceId;
    cudaGetDevice(&deviceId);
    cudaDeviceProp deviceProp;
    cudaGetDeviceProperties(&deviceProp, deviceId);
    int maxThreads = deviceProp.maxThreadsPerBlock;


    // To measure the time, we used this to observe the efficiency of each type
    auto measure = [&](auto&& f) {
        cudaEvent_t start, stop;
        cudaEventCreate(&start);
        cudaEventCreate(&stop);

        cudaEventRecord(start);

        f();

        cudaEventRecord(stop);
        cudaEventSynchronize(stop);

        float ms;
        cudaEventElapsedTime(&ms, start, stop);
        return ms;
    };

    // VARIABLE ADDED FOR THE CLOUD
    int final_value = 0;

    // VARIANT 1: simple kernel
    auto variant1 = [maxMin, measure, maxThreads, &final_value](int* d_input_column, int size) {
        int value = maxMin ? INT_MIN : INT_MAX;
        int* valueDevice = nullptr;

        // The usual CUDA cycle 
        cudaMalloc(&valueDevice, sizeof(int));
        cudaMemcpy(valueDevice, &value, sizeof(int), cudaMemcpyHostToDevice);
        // We adjust the number of threads to the hardware, as always
        int blockSize = std::min(maxThreads, 256);
        int numBlocks = (size + blockSize - 1) / blockSize;
        float kernelTime = measure([&]() {
            MaxMinSimple <<<numBlocks, blockSize >>> (d_input_column, size, maxMin,
                valueDevice);
            cudaDeviceSynchronize();
            });
        cudaMemcpy(&value, valueDevice, sizeof(int), cudaMemcpyDeviceToHost);
        cudaFree(valueDevice);

        final_value = value; // Collect for the Cloud

        if (maxMin)
            printf("Variant 1 - maximum: %d\n", value);
        else
            printf("Variant 1 - minimum: %d\n", value);
    };
    // VARIANT 2: basic pattern
    auto variant2 = [maxMin, maxThreads, &final_value](int* d_input_column, int size) {
        int value = maxMin ?
            INT_MIN : INT_MAX;
        int* valueDevice = nullptr;
        // The usual CUDA cycle 
        cudaMalloc(&valueDevice, sizeof(int));
        cudaMemcpy(valueDevice, &value, sizeof(int), cudaMemcpyHostToDevice);

        int n = (size + 1) / 3;
        // We adjust the number of threads to the hardware, as always
        int blockSize = std::min(maxThreads, 256);
        int numBlocks = (size + blockSize - 1) / blockSize;
        MaxMinBasic <<<numBlocks, blockSize >>> (d_input_column, maxMin, valueDevice,
            n);
        cudaDeviceSynchronize();

        cudaMemcpy(&value, valueDevice, sizeof(int), cudaMemcpyDeviceToHost);
        cudaFree(valueDevice);

        final_value = value; // Collect for the Cloud

        // Print to make it clear
        if (maxMin)
            printf("Variant 2 - maximum: %d\n", value);
        else
            printf("Variant 2 - minimum: %d\n", value);
    };
    // VARIANT 5: Using the fast one of the kernels
    auto variant5 = [maxMin, maxThreads, &final_value](int* d_input_column, int size) {
        int value = maxMin ?
            INT_MIN : INT_MAX;
        int* valueDevice = nullptr;
        // The usual CUDA cycle 
        cudaMalloc(&valueDevice, sizeof(int));
        cudaMemcpy(valueDevice, &value, sizeof(int), cudaMemcpyHostToDevice);

        int n = (size + 1) / 3;
        // We adjust the number of threads to the hardware, as always
        int blockSize = std::min(256, maxThreads);
        int numBlocks = (size + blockSize - 1) / blockSize;
        MaxMinFast <<<numBlocks, blockSize >>> (d_input_column, maxMin, valueDevice,
            n);
        cudaDeviceSynchronize();

        cudaMemcpy(&value, valueDevice, sizeof(int), cudaMemcpyDeviceToHost);
        cudaFree(valueDevice);

        final_value = value; // Collect for the Cloud

        // Print to make it clear
        if (maxMin)
            printf("Variant 5 - maximum: %d\n", value);
        else
            printf("Variant 5 - minimum: %d\n", value);
    };
    // VARIANT 3: intermediate pattern with shared
    auto variant3 = [maxMin, maxThreads, &final_value](int* d_input_column, int size) {
        int value = maxMin ?
            INT_MIN : INT_MAX;
        int* valueDevice = nullptr;

        cudaMalloc(&valueDevice, sizeof(int));
        cudaMemcpy(valueDevice, &value, sizeof(int), cudaMemcpyHostToDevice);
        int n = (size + 1) / 3;
        // We adjust the number of threads to the hardware, as always
        int blockSize = std::min(maxThreads, 288);
        // That's 32*3 (to be a multiple of 6) *3
        int numBlocks = (size + blockSize - 1) / blockSize;
        int smemSize = blockSize * sizeof(int);

        MaxMinIntermediate <<<numBlocks, blockSize, smemSize >>> (
            d_input_column, maxMin, size, valueDevice);
        cudaDeviceSynchronize();

        cudaMemcpy(&value, valueDevice, sizeof(int), cudaMemcpyDeviceToHost);
        cudaFree(valueDevice);

        final_value = value; // Collect for the Cloud

        // Print to make it clear
        if (maxMin)
            printf("Variant 3 - maximum: %d\n", value);
        else
            printf("Variant 3 - minimum: %d\n", value);
    };
    // VARIANT 4: optimized reduction + successive reductions down to ≤10
    auto variant4 = [maxMin, maxThreads, &final_value](int* d_input_column, int size) {
        // We adjust the number of threads to the hardware, as always
        const int threads = std::min(maxThreads, 256);
        int currentSize = size;

        int* d_in = d_input_column;
        int* d_out = nullptr;
        while (true) {
            int blocks = (currentSize + threads * 2 - 1) / (threads * 2);
            int smem_size = threads * sizeof(int);
            // CUDA cycle, as always
            cudaMalloc(&d_out, blocks * sizeof(int));
            // We call the kernel
            reduce6<256>
                <<<blocks, threads, smem_size >>> (d_out, d_in, currentSize, maxMin);
            if (blocks <= 10) {
                std::vector<int> h_partials(blocks);
                cudaMemcpy(h_partials.data(), d_out, blocks * sizeof(int),
                    cudaMemcpyDeviceToHost);
                if (d_in != d_input_column)
                    cudaFree(d_in);
                cudaFree(d_out);

                int value = maxMin ? INT_MIN : INT_MAX;
                for (int v : h_partials)
                    value = maxMin ?
                    std::max(value, v) : std::min(value, v);

                final_value = value; // Collect for the Cloud

                // Print to make it clear
                if (maxMin)
                    printf("Variant 4 - maximum: %d\n", value);
                else
                    printf("Variant 4 - minimum: %d\n", value);
                return;
            }

            if (d_in != d_input_column)
                cudaFree(d_in);
            // We assign at the end
            d_in = d_out;
            d_out = nullptr;
            currentSize = blocks;
        }
    };

    int col = -1;
    auto column = fd.arr_delay;
    // Print to make it clear
    printf("\n\nSelect the column you "
        "want:\n\t(1)DEP_DELAY\n\t(2)ARR_DELAY\n\t(3)WEATHER_DELAY "
        "\n\t(4)DEP_TIME\n\t(5)ARR_TIME");
    while (col < 1 || col > 5) {
        std::cin >> col;
    }

    // Print to make it clear
    int size = fd.size;
    printf("%d\n", size);

    char column_str[50]; // Cloud logic added

    switch (col) {
    case 1:
        column = fd.dep_delay;
        strcpy(column_str, "DEP_DELAY");
        printf("Selected column: DEP_DELAY\n");
        break;
    case 2:
        column = fd.arr_delay;
        strcpy(column_str, "ARR_DELAY");
        printf("Selected column: ARR_DELAY\n");
        break;
    case 3:
        column = fd.weather_delay;
        strcpy(column_str, "WEATHER_DELAY");
        printf("Selected column: WEATHER_DELAY\n");
        break;
    case 4:
        column = fd.dep_time;
        strcpy(column_str, "DEP_TIME");
        printf("Selected column: DEP_TIME\n");
        break;
    case 5:
        column = fd.arr_time;
        strcpy(column_str, "ARR_TIME");
        printf("Selected column: ARR_TIME\n");
        break;
    }

    int* d_int = nullptr;
    cudaMalloc(&d_int, size * sizeof(int));

    int threads = 256;
    int blocks = (size + threads - 1) / threads;

    convertFloatToInt <<<blocks, threads >>> (column, d_int, size);
    cudaDeviceSynchronize();

    float ms_total = 0.0f; // Variable added to collect the time for the Cloud

    if (variant == 1) {
        ms_total = measure([&]() { variant1(d_int, size); });
        printf("It took %fms \n", ms_total);
    }
    if (variant == 2) {
        ms_total = measure([&]() { variant2(d_int, size); });
        printf("It took %fms \n", ms_total);
    }
    if (variant == 3) {
        ms_total = measure([&]() { variant3(d_int, size); });
        printf("It took %fms \n", ms_total);
    }
    if (variant == 4) {
        ms_total = measure([&]() { variant4(d_int, size); });
        printf("It took %fms \n", ms_total);
    }
    if (variant == 5) {
        // All of them are launched to measure the time
        float ms1 = measure([&]() { variant1(d_int, size); });
        printf("It took %fms \n\n", ms1);
        float ms2 = measure([&]() { variant2(d_int, size); });
        printf("It took %fms \n\n", ms2);
        float ms3 = measure([&]() { variant3(d_int, size); });
        printf("It took %fms \n\n", ms3);
        float ms4 = measure([&]() { variant4(d_int, size); });
        printf("It took %fms \n\n", ms4);
        float ms5 = measure([&]() { variant5(d_int, size); });
        printf("It took %fms \n\n", ms5);

        ms_total = ms1 + ms2 + ms3 + ms4 + ms5;
    }

    // New cloud part added
    char user[50];
    int limit = askToSaveToCloud(user);

    if (limit != -1) {
        char param_str[100];
        // We use commas, very important because the | failed on Windows
        sprintf(param_str, "Max(1)/Min(0): %d, Variant: %d, Column: %s", maxMin, variant, column_str);
        char res_str[200];
        sprintf(res_str, "Final Value: %d, Time: %.2f ms", final_value, ms_total);
        // Finally we send the info to the server
        sendDataToCloud(user, "3", param_str, res_str);
    }

    cudaFree(d_int);
    return 0;
}
//--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------

//-------------------------------------------------------PHASE 04. AIRPORT
//HISTOGRAM---------------------------------------------------------------------------------------------------------
__device__ inline int hash_func(int key, int hash_size) {
    // We multiply by a large prime and apply a bitwise mask
    // (hash_size must be a power of 2, e.g. 4096)
    return (key * 2654435761u) & (hash_size - 1);
}

// Converts the seq_id (float) to a real int; flights with no airport (NaN) are marked with -1
__global__ void seqIdToIntKernel(const float* in, int* out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n)
        out[i] = isnan(in[i]) ? -1 : (int)in[i];
}

__global__ void histogram_hash(const int* data, int n, int* hash_keys,
    int* hash_counts,
    int* hash_rowIndex,
    int hash_size, int* insertion_failed) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n)
        return;

    int key = data[i];
    if (key == -1)
        return; // flight with no airport: it isn't counted
    int pos = hash_func(key, hash_size);
    int start = pos;

    while (true) {
        int prev = atomicCAS(&hash_keys[pos], -1, key);
        if (prev == -1) {
            // First thread that inserts this key
            hash_rowIndex[pos] = i;
            // we store the row
            atomicAdd(&hash_counts[pos], 1);
            return;
        }

        if (prev == key) {
            // The key already existed, we just count
            atomicAdd(&hash_counts[pos], 1);
            return;
        }

        pos = (pos + 1) & (hash_size - 1);
        if (pos == start) {
            atomicExch(insertion_failed, 1);
            return;
        }
    }
}

__global__ void compact_hash(const int* hash_keys, const int* hash_counts,
    const int* hash_rowIndex,
    int hash_size, int* keys, int* counts,
    int* rowIndex,
    int* numCats) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= hash_size)
        return;

    int key = hash_keys[i];
    if (key != -1) {
        int pos = atomicAdd(numCats, 1);
        keys[pos] = key;
        counts[pos] = hash_counts[i];
        rowIndex[pos] = hash_rowIndex[i]; // we copy the associated row
    }
}

struct HistogramResult {
    int numCats;
    int* keys;     // Unique IDs (seq_id)
    int* counts;   // Frequencies
    int* rowIndex;
    // row index in FlightData for each category
};

void computeAirportHistogram(
    const FlightData& flights, int threshold,
    int originOrDest, // 0 = origin_seq_id, 1 = dest_seq_id
    cudaStream_t stream = 0) {
    int N = flights.size;
    // Column selection: we convert the float to int on the GPU
    const float* d_column_f = (originOrDest == 0) ? flights.origin_seq_id : flights.dest_seq_id;
    int* d_column = nullptr;
    cudaMalloc(&d_column, N * sizeof(int));
    // Hash table size (power of 2)
    int hash_size = 4096;
    // enough for ~400 categories

    // Allocations on the device
    int* d_hash_keys, * d_hash_counts, * d_failed, * d_hash_rowIndex;
    cudaMalloc(&d_hash_keys, hash_size * sizeof(int));
    cudaMalloc(&d_hash_counts, hash_size * sizeof(int));
    cudaMalloc(&d_hash_rowIndex, hash_size * sizeof(int));
    cudaMalloc(&d_failed, sizeof(int));

    cudaMemsetAsync(d_hash_keys, 0xFF, hash_size * sizeof(int), stream);
    // -1
    cudaMemsetAsync(d_hash_counts, 0, hash_size * sizeof(int), stream);
    cudaMemsetAsync(d_hash_rowIndex, 0xFF, hash_size * sizeof(int), stream);
    // -1
    cudaMemsetAsync(d_failed, 0, sizeof(int), stream);

    // Kernel launch
    int block = 256;
    int grid = (N + block - 1) / block;
    //We convert to int, and the NaNs to -1
    seqIdToIntKernel <<<grid, block, 0, stream >>> (d_column_f, d_column, N);
    histogram_hash <<<grid, block, 0, stream >>> (d_column, N, d_hash_keys,
        d_hash_counts,
        d_hash_rowIndex,
        hash_size, d_failed);
    // Check whether there was an overflow (table full)
    int failed = 0;
    cudaMemcpyAsync(&failed, d_failed, sizeof(int), cudaMemcpyDeviceToHost,
        stream);
    cudaStreamSynchronize(stream);
    if (failed) {
        printf("ERROR: hash table too small, increase hash_size.\n");
        exit(1);
    }

    // Compaction
    int* d_keys, * d_counts, * d_rowIndex, * d_numCats;
    cudaMalloc(&d_keys, hash_size * sizeof(int));
    cudaMalloc(&d_counts, hash_size * sizeof(int));
    cudaMalloc(&d_rowIndex, hash_size * sizeof(int));
    cudaMalloc(&d_numCats, sizeof(int));

    cudaMemsetAsync(d_numCats, 0, sizeof(int), stream);
    int grid2 = (hash_size + block - 1) / block;
    compact_hash <<<grid2, block, 0, stream >>> (
        d_hash_keys, d_hash_counts, d_hash_rowIndex,
        hash_size, d_keys, d_counts, d_rowIndex,
        d_numCats);
    // Copy the number of categories
    int numCats;
    cudaMemcpyAsync(&numCats, d_numCats, sizeof(int), cudaMemcpyDeviceToHost,
        stream);
    cudaStreamSynchronize(stream);
    // Copy the results to the host
    int* h_keys = (int*)malloc(numCats * sizeof(int));
    int* h_counts = (int*)malloc(numCats * sizeof(int));
    int* h_rowIndex = (int*)malloc(numCats * sizeof(int));

    cudaMemcpy(h_keys, d_keys, numCats * sizeof(int), cudaMemcpyDeviceToHost);
    cudaMemcpy(h_counts, d_counts, numCats * sizeof(int), cudaMemcpyDeviceToHost);
    cudaMemcpy(h_rowIndex, d_rowIndex, numCats * sizeof(int),
        cudaMemcpyDeviceToHost);
    // Filtering by threshold (on the CPU)
    int outCount = 0;
    for (int i = 0; i < numCats; i++) {
        if (h_counts[i] >= threshold)
            outCount++;
    }

    // Compact the filtered results
    int* f_keys = (int*)malloc(outCount * sizeof(int));
    int* f_counts = (int*)malloc(outCount * sizeof(int));
    int* f_rowIndex = (int*)malloc(outCount * sizeof(int));

    int idx = 0;
    for (int i = 0; i < numCats; i++) {
        if (h_counts[i] >= threshold) {
            f_keys[idx] = h_keys[i];
            f_counts[idx] = h_counts[i];
            f_rowIndex[idx] = h_rowIndex[i]; // we also store the row
            idx++;
        }
    }

    // Free the device
    cudaFree(d_hash_keys);
    cudaFree(d_hash_counts);
    cudaFree(d_hash_rowIndex);
    cudaFree(d_failed);
    cudaFree(d_keys);
    cudaFree(d_counts);
    cudaFree(d_rowIndex);
    cudaFree(d_numCats);
    cudaFree(d_column);

    free(h_keys);
    free(h_counts);
    free(h_rowIndex);

    // Final result
    HistogramResult result;
    result.numCats = outCount;
    result.keys = f_keys;
    result.counts = f_counts;
    result.rowIndex = f_rowIndex;

    //To copy the codes to the GPU
    // We copy the airports column from the GPU to the CPU
    std::vector<char> airport_h(N * 4);
    if (originOrDest == 0) {
        cudaMemcpy(airport_h.data(), flights.origin_airport, N * 4 * sizeof(char),
            cudaMemcpyDeviceToHost);
    }
    else {
        cudaMemcpy(airport_h.data(), flights.dest_airport, N * 4 * sizeof(char),
            cudaMemcpyDeviceToHost);
    }

    // Sort categories descending by flight count so both console and API output are ordered
    std::vector<int> order(result.numCats);
    for (int i = 0; i < result.numCats; i++) order[i] = i;
    std::sort(order.begin(), order.end(), [&](int a, int b) {
        return result.counts[a] > result.counts[b];
    });

    std::vector<int> s_keys(result.numCats), s_counts(result.numCats), s_rows(result.numCats);
    for (int i = 0; i < result.numCats; i++) {
        s_keys[i] = result.keys[order[i]];
        s_counts[i] = result.counts[order[i]];
        s_rows[i] = result.rowIndex[order[i]];
    }
    if (result.numCats > 0) {
        memcpy(result.keys, s_keys.data(), result.numCats * sizeof(int));
        memcpy(result.counts, s_counts.data(), result.numCats * sizeof(int));
        memcpy(result.rowIndex, s_rows.data(), result.numCats * sizeof(int));
    }

    // Print aligned horizontal histogram: [####...   ] | IATA (count, seq_id=...)
    const char* modeLabel = (originOrDest == 0) ? "Origin" : "Destination";
    const int maxBarWidth = 40;
    std::cout << "\n=== AIRPORT HISTOGRAM (" << modeLabel
        << " | Threshold >= " << threshold
        << " | Shown: " << result.numCats << " / " << numCats << ") ===\n\n";

    if (result.numCats == 0) {
        std::cout << "No airports match the selected threshold.\n";
    } else {
        int maxCount = result.counts[0];
        for (int i = 0; i < result.numCats; i++) {
            int id = result.keys[i];
            int count = result.counts[i];
            int row = result.rowIndex[i];

            char code[5] = { 0, 0, 0, 0, 0 };
            memcpy(code, &airport_h[row * 4], 4);

            int barLength = (maxCount > 0) ? (int)((double)count / maxCount * maxBarWidth) : 0;
            if (barLength == 0 && count > 0) barLength = 1;

            for (int j = 0; j < barLength; j++) std::cout << "#";
            for (int j = barLength; j < maxBarWidth; j++) std::cout << " ";
            std::cout << " | " << std::left << std::setw(4) << code
                << " (" << std::right << std::setw(8) << count
                << ", seq_id=" << id << ")\n";
        }
    }
    std::cout << "\nTotal shown: " << result.numCats << "\n\n";

    // New cloud part created to send the data (Phase 4)
    char user[50];
    int limit = askToSaveToCloud(user);

    if (limit != -1) {
        char param_str[100];
        // As before, we use commas and not vertical bars so it doesn't give an error
        sprintf(param_str, "Threshold: %d, Origin(0)/Destination(1): %d", threshold, originOrDest);

        int send_limit = std::min(result.numCats, limit);
        char* res_str_list = (char*)malloc((send_limit * 50 + 50) * sizeof(char));
        strcpy(res_str_list, "");

        for (int i = 0; i < send_limit; i++) {
            char code[5] = { 0, 0, 0, 0, 0 };
            memcpy(code, &airport_h[result.rowIndex[i] * 4], 4);

            char item_tmp[50];
            // The %.4s is very important, as before, so the number doesn't cause a failure
            sprintf(item_tmp, "%.4s: %d flights", code, result.counts[i]);
            strcat(res_str_list, item_tmp);
            if (i < send_limit - 1) strcat(res_str_list, "##");
        }
        if (send_limit == 0) strcpy(res_str_list, "No airport meets the threshold");

        // Finally we send the data to the cloud, as always
        sendDataToCloud(user, "4", param_str, res_str_list);
        free(res_str_list);
    }

}

//----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------

// Main HOST function
int main() {
    // Predefined path
    char path[PATH_SIZE] = "C:\\Archivos\\Airline_dataset.csv";
    printf(
        "EL1 PAP 2026\n"); // media/diego/14AA227EAA225C8C/Archivos/Airline_dataset_mini.csv

    select_path(path);
    // We define initially
    FlightData fd;
    int quit = 0;
    int choice;
    int minMax = -1;
    int maxMinVariant = -1;
    int threshold = -1;
    int originOrDest = -1;
    while (quit == 0) {
        // Show options
        printf("Options menu:\n\t(1) Change path\n\t(2) Show first "
            "lines of the file\n\t(3) Load the data\n\t(4) Exit\n\t(5) "
            "Show GPU data \n\t(6) Departure delays or early departures\n\t(7) "
            "Arrival delays or early arrivals\n\t"
            "(8) Show maximum or minimum\n\t(9) Show histogram");

        printf("\n");
        std::cin >> choice;
        std::cin.ignore(10000, '\n');
        std::cout << choice;
        if (!std::cin) {
            std::cin.clear();
            std::cin.ignore(10000, '\n');
            std::cout << "Invalid input. Please try again.\n";
            continue;
        }

        // options menu
        switch (choice) {
        case 1:
            std::cout << "Changing path...\n";
            select_path(path);
            break;

        case 2:
            std::cout << "Showing first lines...\n";
            first_values(path, 10000);
            break;

        case 3: {
            std::cout << "Loading data...\n";
            fd = loadCSVDirectToGPU(path);
            break;
        }
        case 4:
            std::cout << "Exiting...\n";
            quit = 1;
            break;
        case 5:
            checkGPUMemory(fd);
            break;
        case 6:
            showDepartureDelaysCPU(fd);
            break;
        case 7:
            showArrivalDelaysCPU(fd);
            break;
        case 8:

            while (minMax != 0 && minMax != 1) {
                std::cout << "Compute the minimum (0) or the maximum (1)\n\t";
                std::cin >> minMax;
            }
            while (maxMinVariant < 1 || maxMinVariant > 5) {
                std::cout << "Which variant?\n(1) Simple\n(2) Basic\n(3) "
                    "Intermediate\n(4) Reduction pattern\n(5) All\n\t";
                std::cin >> maxMinVariant;
            }

            computeMaxMin(fd, minMax, maxMinVariant);
            minMax = -1;
            maxMinVariant = -1;
            break;
        case 9:
            while (originOrDest != 0 && originOrDest != 1) {
                std::cout << "Use the origin (0) or the destination (1)\n\t";
                std::cin >> originOrDest;
            }
            while (threshold < 0) {
                std::cout << "Which threshold? \n\t";
                std::cin >> threshold;
            }

            computeAirportHistogram(fd, threshold, originOrDest);
            originOrDest = -1;
            threshold = -1;
            break;

        default:
            std::cout << "Invalid option.\n";
            break;
        }
    }
}
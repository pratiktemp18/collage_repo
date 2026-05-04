#include <iostream>
#include <vector>
#include <queue>
#include <omp.h>
using namespace std;

int main() {
    vector<vector<int>> g = {
        {1,2},
        {0,3},
        {0},
        {1}
    };

    vector<bool> visited(4, false);
    queue<int> q;

    q.push(0);
    visited[0] = true;

    while (!q.empty()) {
        int node = q.front();
        q.pop();

        cout << node << " ";

        #pragma omp parallel for
        for (int i = 0; i < g[node].size(); i++) {
            int n = g[node][i];

            if (!visited[n]) {
                #pragma omp critical
                {
                    if (!visited[n]) {
                        visited[n] = true;
                        q.push(n);
                    }
                }
            }
        }
    }
}


//dfs

#include <iostream>
#include <vector>
#include <stack>
#include <omp.h>
using namespace std;

int main() {
    vector<vector<int>> g = {
        {1,2},
        {0,3},
        {0},
        {1}
    };

    vector<bool> visited(4, false);
    stack<int> s;

    s.push(0);
    visited[0] = true;

    while (!s.empty()) {
        int node = s.top();
        s.pop();

        cout << node << " ";

        #pragma omp parallel for
        for (int i = 0; i < g[node].size(); i++) {
            int n = g[node][i];

            if (!visited[n]) {
                #pragma omp critical
                {
                    if (!visited[n]) {
                        visited[n] = true;
                        s.push(n);
                    }
                }
            }
        }
    }
}

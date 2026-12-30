#include <boost/archive/text_iarchive.hpp>
#include <boost/archive/text_oarchive.hpp>
#include <sstream>

int main() {
    std::stringstream stream;
    const int saved = 42;
    { boost::archive::text_oarchive out(stream); out << saved; }
    int loaded = 0;
    { boost::archive::text_iarchive in(stream); in >> loaded; }
    return loaded == saved ? 0 : 1;
}
